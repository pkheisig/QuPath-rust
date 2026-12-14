// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Native desktop WebView shell (`tao` + `wry` WKWebView on macOS, WebView2 on Windows)
//! with OS-native `rfd` file dialogs attached to the app window.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[cfg(any(target_os = "macos", target_os = "windows"))]
mod imp {
    use super::*;
    use std::sync::atomic::AtomicIsize;
    use std::sync::Mutex;
    use tao::dpi::LogicalSize;
    use tao::event::{Event, WindowEvent};
    use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy};
    use tao::window::WindowBuilder;
    #[cfg(target_os = "macos")]
    use wry::DragDropEvent;
    use wry::{NewWindowResponse, WebContext, WebViewBuilder};

    #[derive(Debug, Clone)]
    pub enum WindowEventCmd {
        Focus,
        Shutdown,
        OpenDroppedPaths(Vec<PathBuf>),
    }

    #[derive(Clone, Default)]
    pub struct WindowHandle {
        proxy: Arc<Mutex<Option<EventLoopProxy<WindowEventCmd>>>>,
        running: Arc<AtomicBool>,
        #[cfg_attr(not(target_os = "windows"), allow(dead_code))]
        hwnd: Arc<AtomicIsize>,
    }

    impl WindowHandle {
        pub fn new() -> Self {
            Self::default()
        }

        fn attach(&self, proxy: EventLoopProxy<WindowEventCmd>) {
            if let Ok(mut guard) = self.proxy.lock() {
                *guard = Some(proxy);
            }
        }

        pub fn focus(&self) -> bool {
            self.proxy
                .lock()
                .ok()
                .and_then(|g| g.as_ref().map(|p| p.send_event(WindowEventCmd::Focus).is_ok()))
                .unwrap_or(false)
        }

        pub fn shutdown(&self) {
            if let Ok(guard) = self.proxy.lock() {
                if let Some(proxy) = guard.as_ref() {
                    let _ = proxy.send_event(WindowEventCmd::Shutdown);
                }
            }
        }

        pub fn is_running(&self) -> bool {
            self.running.load(Ordering::Acquire)
        }

        /// Open native file picker for `.qpproj` or `.ome.tif`/`.tif`/`.tiff`.
        /// Returns `Some(Some(path))` if chosen, `Some(None)` if cancelled, `None` if no native window is active.
        pub fn pick_project_or_slide(&self, start: Option<PathBuf>) -> Option<Option<PathBuf>> {
            if !self.running.load(Ordering::Acquire) {
                return None;
            }
            let hwnd = self.hwnd.load(Ordering::Acquire);
            std::panic::catch_unwind(move || pick_project_dialog(start, hwnd)).ok()
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn block_on<F: std::future::Future>(future: F) -> F::Output {
        use std::task::{Context, Poll, Wake, Waker};
        struct ThreadWaker(std::thread::Thread);
        impl Wake for ThreadWaker {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
        }
        let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
        let mut context = Context::from_waker(&waker);
        let mut future = std::pin::pin!(future);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
            std::thread::park();
        }
    }

    #[cfg(target_os = "macos")]
    fn pick_project_dialog(start: Option<PathBuf>, _hwnd: isize) -> Option<PathBuf> {
        let mut dialog = rfd::AsyncFileDialog::new()
            .set_title("Open QuPath Project or Slide")
            .add_filter("QuPath Projects & Slides", &["qpproj", "tif", "tiff"]);
        if let Some(dir) = start {
            dialog = dialog.set_directory(dir);
        }
        block_on(dialog.pick_file()).map(|h| h.path().to_path_buf())
    }

    #[cfg(target_os = "windows")]
    struct DialogOwner(raw_window_handle::Win32WindowHandle);

    #[cfg(target_os = "windows")]
    impl DialogOwner {
        fn new(hwnd: isize) -> Option<Self> {
            std::num::NonZeroIsize::new(hwnd)
                .map(|hwnd| Self(raw_window_handle::Win32WindowHandle::new(hwnd)))
        }
    }

    #[cfg(target_os = "windows")]
    impl raw_window_handle::HasWindowHandle for DialogOwner {
        fn window_handle(
            &self,
        ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
            Ok(unsafe {
                raw_window_handle::WindowHandle::borrow_raw(
                    raw_window_handle::RawWindowHandle::Win32(self.0),
                )
            })
        }
    }

    #[cfg(target_os = "windows")]
    impl raw_window_handle::HasDisplayHandle for DialogOwner {
        fn display_handle(
            &self,
        ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
            Ok(raw_window_handle::DisplayHandle::windows())
        }
    }

    #[cfg(target_os = "windows")]
    fn pick_project_dialog(start: Option<PathBuf>, hwnd: isize) -> Option<PathBuf> {
        let mut dialog = rfd::FileDialog::new()
            .set_title("Open QuPath Project or Slide")
            .add_filter("QuPath Projects & Slides", &["qpproj", "tif", "tiff"])
            .add_filter("All files", &["*"]);
        if let Some(dir) = start {
            dialog = dialog.set_directory(dir);
        }
        if let Some(owner) = DialogOwner::new(hwnd) {
            dialog = dialog.set_parent(&owner);
        }
        dialog.pick_file()
    }

    #[cfg(target_os = "windows")]
    fn attach_windows_webview_drop(
        webview: &wry::WebView,
        proxy: EventLoopProxy<WindowEventCmd>,
    ) {
        use webview2_com::Microsoft::Web::WebView2::Win32::{
            ICoreWebView2Controller4, ICoreWebView2File, ICoreWebView2FileSystemHandle,
            ICoreWebView2WebMessageReceivedEventArgs2,
        };
        use webview2_com::{take_pwstr, WebMessageReceivedEventHandler};
        use windows_core::{Interface, PWSTR};
        use wry::WebViewExtWindows;

        let controller = webview.controller();
        unsafe {
            if let Ok(c4) = controller.cast::<ICoreWebView2Controller4>() {
                let _ = c4.SetAllowExternalDrop(true);
            }
        }

        let core = webview.webview();
        let handler = WebMessageReceivedEventHandler::create(Box::new(move |_sender, args| {
            let Some(args) = args else {
                return Ok(());
            };
            let mut msg_pwstr = PWSTR::null();
            let msg = unsafe {
                if args.TryGetWebMessageAsString(&mut msg_pwstr).is_ok() && !msg_pwstr.is_null() {
                    take_pwstr(msg_pwstr)
                } else {
                    String::new()
                }
            };
            if msg != "qupath-drop" {
                return Ok(());
            }
            let Ok(args2) = args.cast::<ICoreWebView2WebMessageReceivedEventArgs2>() else {
                return Ok(());
            };
            let Ok(collection) = (unsafe { args2.AdditionalObjects() }) else {
                return Ok(());
            };
            let mut count = 0u32;
            if unsafe { collection.Count(&mut count) }.is_err() || count == 0 {
                return Ok(());
            }
            let mut paths = Vec::with_capacity(count as usize);
            for i in 0..count {
                let Ok(obj) = (unsafe { collection.GetValueAtIndex(i) }) else {
                    continue;
                };
                let mut extracted: Option<String> = None;
                if let Ok(file) = obj.cast::<ICoreWebView2File>() {
                    let mut p = PWSTR::null();
                    if unsafe { file.Path(&mut p) }.is_ok() && !p.is_null() {
                        extracted = Some(take_pwstr(p));
                    }
                } else if let Ok(handle) = obj.cast::<ICoreWebView2FileSystemHandle>() {
                    let mut p = PWSTR::null();
                    if unsafe { handle.Path(&mut p) }.is_ok() && !p.is_null() {
                        extracted = Some(take_pwstr(p));
                    }
                }
                if let Some(s) = extracted {
                    if !s.is_empty() {
                        let pb = PathBuf::from(s);
                        if !paths.contains(&pb) {
                            paths.push(pb);
                        }
                    }
                }
            }
            if !paths.is_empty() {
                let _ = proxy.send_event(WindowEventCmd::OpenDroppedPaths(paths));
            }
            Ok(())
        }));

        let mut token = 0i64;
        unsafe {
            let _ = core.add_WebMessageReceived(&handler, &mut token);
        }
    }

    fn confirm_discard() -> bool {
        use rfd::{MessageButtons, MessageDialog, MessageDialogResult, MessageLevel};
        let answer = MessageDialog::new()
            .set_title("QuPath-Rust")
            .set_description("Discard unsaved changes and close?")
            .set_level(MessageLevel::Warning)
            .set_buttons(MessageButtons::OkCancelCustom("Discard".into(), "Cancel".into()))
            .show();
        answer == MessageDialogResult::Custom("Discard".into()) || answer == MessageDialogResult::Ok
    }

    fn is_local_url(url: &str) -> bool {
        url.starts_with("http://127.0.0.1:")
            || url.starts_with("http://localhost:")
            || url.starts_with("blob:")
            || url.starts_with("data:")
            || url.starts_with("about:")
    }

    #[cfg(target_os = "macos")]
    fn configure_macos_menu() {
        use objc2::{sel, MainThreadOnly};
        use objc2_app_kit::{
            NSApplication, NSApplicationActivationPolicy, NSEventModifierFlags, NSMenu, NSMenuItem,
        };
        use objc2_foundation::{MainThreadMarker, NSString};

        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        let app = NSApplication::sharedApplication(mtm);
        app.setActivationPolicy(NSApplicationActivationPolicy::Regular);

        let main_menu = NSMenu::new(mtm);

        let app_menu_item = NSMenuItem::new(mtm);
        let app_menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str("QuPath-Rust"));
        unsafe {
            let hide = NSMenuItem::initWithTitle_action_keyEquivalent(
                NSMenuItem::alloc(mtm),
                &NSString::from_str("Hide QuPath-Rust"),
                Some(sel!(hide:)),
                &NSString::from_str("h"),
            );
            app_menu.addItem(&hide);

            let hide_others = NSMenuItem::initWithTitle_action_keyEquivalent(
                NSMenuItem::alloc(mtm),
                &NSString::from_str("Hide Others"),
                Some(sel!(hideOtherApplications:)),
                &NSString::from_str("h"),
            );
            hide_others.setKeyEquivalentModifierMask(
                NSEventModifierFlags::Command | NSEventModifierFlags::Option,
            );
            app_menu.addItem(&hide_others);

            app_menu.addItem(&NSMenuItem::separatorItem(mtm));

            let quit = NSMenuItem::initWithTitle_action_keyEquivalent(
                NSMenuItem::alloc(mtm),
                &NSString::from_str("Quit QuPath-Rust"),
                Some(sel!(performClose:)),
                &NSString::from_str("q"),
            );
            app_menu.addItem(&quit);
        }
        app_menu_item.setSubmenu(Some(&app_menu));
        main_menu.addItem(&app_menu_item);

        // Edit menu so Cmd+C / Cmd+V / Cmd+X / Cmd+A / Cmd+Z work inside WKWebView
        let edit_menu_item = NSMenuItem::new(mtm);
        let edit_menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str("Edit"));
        unsafe {
            for (title, action, key) in [
                ("Undo", sel!(undo:), "z"),
                ("Redo", sel!(redo:), "Z"),
                ("Cut", sel!(cut:), "x"),
                ("Copy", sel!(copy:), "c"),
                ("Paste", sel!(paste:), "v"),
                ("Select All", sel!(selectAll:), "a"),
            ] {
                let item = NSMenuItem::initWithTitle_action_keyEquivalent(
                    NSMenuItem::alloc(mtm),
                    &NSString::from_str(title),
                    Some(action),
                    &NSString::from_str(key),
                );
                edit_menu.addItem(&item);
            }
        }
        edit_menu_item.setSubmenu(Some(&edit_menu));
        main_menu.addItem(&edit_menu_item);

        let win_menu_item = NSMenuItem::new(mtm);
        let win_menu = NSMenu::initWithTitle(NSMenu::alloc(mtm), &NSString::from_str("Window"));
        unsafe {
            for (title, action, key) in [
                ("Minimize", sel!(performMiniaturize:), "m"),
                ("Close Window", sel!(performClose:), "w"),
            ] {
                let item = NSMenuItem::initWithTitle_action_keyEquivalent(
                    NSMenuItem::alloc(mtm),
                    &NSString::from_str(title),
                    Some(action),
                    &NSString::from_str(key),
                );
                win_menu.addItem(&item);
            }
        }
        win_menu_item.setSubmenu(Some(&win_menu));
        main_menu.addItem(&win_menu_item);

        app.setMainMenu(Some(&main_menu));
        #[allow(deprecated)]
        app.activateIgnoringOtherApps(true);
    }

    pub fn run_native_window(
        url: &str,
        data_dir: &Path,
        handle: WindowHandle,
        shutdown_flag: Arc<AtomicBool>,
        slides: Arc<crate::slides::SlideManager>,
        on_exit: Box<dyn FnOnce() + Send>,
    ) -> Result<(), String> {
        let event_loop = EventLoopBuilder::<WindowEventCmd>::with_user_event().build();
        let drop_proxy = event_loop.create_proxy();
        handle.attach(event_loop.create_proxy());

        let window = WindowBuilder::new()
            .with_title("QuPath-Rust")
            .with_inner_size(LogicalSize::new(1440.0, 920.0))
            .with_min_inner_size(LogicalSize::new(960.0, 620.0))
            .with_maximized(true)
            .build(&event_loop)
            .map_err(|e| format!("Failed to create native window: {e}"))?;

        #[cfg(target_os = "windows")]
        {
            use tao::platform::windows::WindowExtWindows;
            handle.hwnd.store(window.hwnd(), Ordering::Release);
        }

        #[cfg(target_os = "macos")]
        configure_macos_menu();

        let webview_profile = data_dir.join("webview-profile");
        let _ = std::fs::create_dir_all(&webview_profile);
        let mut web_context = WebContext::new(Some(webview_profile));

        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
        let mut builder = WebViewBuilder::new_with_web_context(&mut web_context)
            .with_url(url)
            .with_back_forward_navigation_gestures(false)
            .with_accept_first_mouse(true)
            .with_navigation_handler(|nav_url| is_local_url(&nav_url))
            .with_new_window_req_handler(|req_url, _features| {
                if is_local_url(&req_url) {
                    NewWindowResponse::Allow
                } else {
                    NewWindowResponse::Deny
                }
            });

        // On macOS, wry's NSDraggingDestination handler works reliably on WKWebView.
        // On Windows, wry's `with_drag_drop_handler` calls `SetAllowExternalDrop(false)` and
        // injects OLE `IDropTarget` once during build() onto the initial `about:blank` child HWND,
        // which WebView2 destroys and replaces on navigation — leaving the live
        // `Chrome_RenderWidgetHostHWND` with `OleDropTargetInterface = 0` (red stop cursor).
        // Instead, on Windows we keep WebView2's native `AllowExternalDrop(true)` and extract the
        // exact native filesystem paths (files, folders, UNC shares) from WebView2's
        // `WebMessageReceived` `AdditionalObjects` (`ICoreWebView2File` / `ICoreWebView2FileSystemHandle`).
        #[cfg(target_os = "macos")]
        {
            let mac_drop_proxy = drop_proxy.clone();
            builder = builder.with_drag_drop_handler(move |event| match event {
                DragDropEvent::Drop { paths, .. } => {
                    if !paths.is_empty() {
                        let _ = mac_drop_proxy.send_event(WindowEventCmd::OpenDroppedPaths(paths));
                    }
                    true
                }
                DragDropEvent::Enter { .. }
                | DragDropEvent::Over { .. }
                | DragDropEvent::Leave => true,
                _ => false,
            });
        }

        let webview = builder
            .build(&window)
            .map_err(|e| format!("Failed to initialize native WebView: {e}"))?;

        #[cfg(target_os = "windows")]
        attach_windows_webview_drop(&webview, drop_proxy.clone());

        let mut on_exit = Some(on_exit);
        let mut webview_holder = Some(webview);
        let running = handle.running.clone();
        running.store(true, Ordering::Release);

        #[cfg(target_os = "macos")]
        {
            use tao::platform::macos::EventLoopExtMacOS;
            let mut event_loop = event_loop;
            event_loop.set_activation_policy(tao::platform::macos::ActivationPolicy::Regular);
            configure_macos_menu();
            event_loop.run(move |event, _, control_flow| {
                *control_flow = ControlFlow::Wait;
                if shutdown_flag.load(Ordering::Relaxed) {
                    let _ = webview_holder.take();
                    running.store(false, Ordering::Release);
                    if let Some(cb) = on_exit.take() {
                        cb();
                    }
                    *control_flow = ControlFlow::Exit;
                    return;
                }
                match event {
                    Event::UserEvent(WindowEventCmd::Focus) => {
                        window.set_minimized(false);
                        window.set_focus();
                    }
                    Event::WindowEvent {
                        event: WindowEvent::DroppedFile(path),
                        ..
                    } => {
                        let _ = drop_proxy.send_event(WindowEventCmd::OpenDroppedPaths(vec![path]));
                    }
                    Event::UserEvent(WindowEventCmd::OpenDroppedPaths(paths)) => {
                        if let Some(chosen) = crate::project::select_dropped_path(&paths) {
                            window.set_minimized(false);
                            window.set_focus();
                            if let Some(ref wv) = webview_holder {
                                if let Ok(json_path) =
                                    serde_json::to_string(&chosen.to_string_lossy())
                                {
                                    let js = format!(
                                        "window.__qupathPendingPath={json_path};if(typeof window.__qupathOpenPath==='function')window.__qupathOpenPath({json_path});"
                                    );
                                    let _ = wv.evaluate_script(&js);
                                }
                            }
                        }
                    }
                    Event::WindowEvent { event: WindowEvent::CloseRequested, .. }
                        if slides.has_dirty_slides() && !confirm_discard() => {}
                    Event::UserEvent(WindowEventCmd::Shutdown)
                    | Event::WindowEvent {
                        event: WindowEvent::CloseRequested,
                        ..
                    } => {
                        let _ = webview_holder.take();
                        running.store(false, Ordering::Release);
                        if let Some(cb) = on_exit.take() {
                            cb();
                        }
                        *control_flow = ControlFlow::Exit;
                    }
                    _ => {}
                }
            });
        }

        #[cfg(target_os = "windows")]
        {
            event_loop.run(move |event, _, control_flow| {
                *control_flow = ControlFlow::Wait;
                if shutdown_flag.load(Ordering::Relaxed) {
                    let _ = webview_holder.take();
                    running.store(false, Ordering::Release);
                    if let Some(cb) = on_exit.take() {
                        cb();
                    }
                    *control_flow = ControlFlow::Exit;
                    return;
                }
                match event {
                    Event::UserEvent(WindowEventCmd::Focus) => {
                        window.set_minimized(false);
                        window.set_focus();
                    }
                    Event::WindowEvent {
                        event: WindowEvent::DroppedFile(path),
                        ..
                    } => {
                        let _ = drop_proxy.send_event(WindowEventCmd::OpenDroppedPaths(vec![path]));
                    }
                    Event::UserEvent(WindowEventCmd::OpenDroppedPaths(paths)) => {
                        if let Some(chosen) = crate::project::select_dropped_path(&paths) {
                            window.set_minimized(false);
                            window.set_focus();
                            if let Some(ref wv) = webview_holder {
                                if let Ok(json_path) =
                                    serde_json::to_string(&chosen.to_string_lossy())
                                {
                                    let js = format!(
                                        "window.__qupathPendingPath={json_path};if(typeof window.__qupathOpenPath==='function')window.__qupathOpenPath({json_path});"
                                    );
                                    let _ = wv.evaluate_script(&js);
                                }
                            }
                        }
                    }
                    Event::WindowEvent { event: WindowEvent::CloseRequested, .. }
                        if slides.has_dirty_slides() && !confirm_discard() => {}
                    Event::UserEvent(WindowEventCmd::Shutdown)
                    | Event::WindowEvent {
                        event: WindowEvent::CloseRequested,
                        ..
                    } => {
                        let _ = webview_holder.take();
                        running.store(false, Ordering::Release);
                        if let Some(cb) = on_exit.take() {
                            cb();
                        }
                        *control_flow = ControlFlow::Exit;
                    }
                    _ => {}
                }
            });
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
mod imp {
    use super::*;

    #[derive(Clone, Default)]
    pub struct WindowHandle;

    impl WindowHandle {
        pub fn new() -> Self {
            Self
        }
        pub fn focus(&self) -> bool {
            false
        }
        pub fn shutdown(&self) {}
        pub fn is_running(&self) -> bool {
            false
        }
        pub fn pick_project_or_slide(&self, _start: Option<PathBuf>) -> Option<Option<PathBuf>> {
            None
        }
    }

    pub fn run_native_window(
        _url: &str,
        _data_dir: &Path,
        _handle: WindowHandle,
        _shutdown_flag: Arc<AtomicBool>,
        _slides: Arc<crate::slides::SlideManager>,
        on_exit: Box<dyn FnOnce() + Send>,
    ) -> Result<(), String> {
        on_exit();
        Err("Native WebView window is only built on macOS and Windows".into())
    }
}

#[cfg(target_os = "macos")]
pub(crate) use imp::block_on;
pub use imp::{run_native_window, WindowHandle};
