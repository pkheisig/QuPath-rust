#!/usr/bin/env python3
"""Exercise the built desktop frontend against its real headless backend.

Usage: python qupath-frontend/tests/menu-smoke.py /path/to/qupath-desktop
Requires Python Playwright and its Chromium browser installation.
"""
import argparse
import os
from pathlib import Path
import queue
import re
import shutil
import sys
import subprocess
import tempfile
import threading

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'qupath-extension-bioformats/src/test/resources/images/cells/cells.ome.tif'
MENUS = ('File', 'Edit', 'Tools', 'View', 'Objects', 'TMA', 'Measure',
         'Automate', 'Analyze', 'Classify', 'Extensions', 'Window', 'Help')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path, help='built qupath-desktop executable')
    args = parser.parse_args()
    executable = args.executable.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='qupath-menu-smoke-') as tmp:
        work = Path(tmp)
        slide = work / FIXTURE.name
        if sys.platform == 'darwin':
            subprocess.run(['cp', '-c', FIXTURE, slide], check=True)
        else:
            shutil.copyfile(FIXTURE, slide)
        for name in ('home', 'data', 'cache', 'config', 'profile'):
            (work / name).mkdir()
        env = os.environ.copy()
        env.update(HOME=str(work / 'home'), USERPROFILE=str(work / 'home'),
                   QUPATH_RUST_CACHE_DIR=str(work / 'cache'), XDG_DATA_HOME=str(work / 'data'), XDG_CACHE_HOME=str(work / 'cache'),
                   XDG_CONFIG_HOME=str(work / 'config'), APPDATA=str(work / 'data'),
                   LOCALAPPDATA=str(work / 'cache'))
        process = subprocess.Popen([str(executable), '--headless', '--port', '0', '--data-dir', str(work / 'data')],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                   text=True, env=env)
        lines = queue.Queue()
        def read_stderr():
            for line in process.stderr:
                lines.put(line)
            lines.put(None)
        threading.Thread(target=read_stderr, daemon=True).start()
        try:
            url = None
            while url is None:
                line = lines.get(timeout=30)
                if line is None:
                    raise RuntimeError('Desktop server exited before announcing its URL')
                match = re.search(r'listening at (http://127\.0\.0\.1:\d+/)', line)
                if match:
                    url = match.group(1)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True, executable_path=os.environ.get('CHROMIUM_PATH'),
                                                      args=['--enable-unsafe-swiftshader', '--renderer-process-limit=2'])
                try:
                    context = browser.new_context(viewport={'width': 1728, 'height': 1117}, device_scale_factor=2)
                    page = context.new_page()
                    errors = []
                    page.on('pageerror', lambda error: errors.append(str(error)))
                    page.on('dialog', lambda dialog: (errors.append('Unexpected dialog: ' + dialog.message), dialog.dismiss()))
                    page.goto(url, wait_until='domcontentloaded')
                    expect(page.locator('.qp-menubar .qp-menu')).to_have_count(len(MENUS))
                    check_menus(page, False)
                    page.evaluate('(path) => window.__qupathOpenPath(path)', str(slide))
                    expect(page).to_have_title(re.compile(r'cells\.ome\.tif'), timeout=60000)
                    check_menus(page, True)
                    check_automation(page)
                    assert not errors, 'Page errors or dialogs: ' + '; '.join(errors)
                    context.close()
                finally:
                    browser.close()
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stderr.close()
    print('Menu smoke test passed (empty and slide).')


def check_automation(page):
    def command(menu, label):
        page.locator('.qp-menubar').get_by_role('menuitem', name=menu, exact=True).click()
        item = page.get_by_role('menuitem', name=label, exact=True)
        expect(item).to_be_enabled()
        item.click()

    def annotations_count():
        return page.evaluate("""async () =>
            (await (await fetch('/api/slide/0/annotations')).json()).annotations.length""")

    command('Automate', 'Script editor')
    source = page.get_by_label('Script source')
    expect(source).to_be_visible()
    run = page.get_by_role('button', name='Run', exact=True)
    source.fill('createRectangleAnnotation(10, 10, 20, 20)\nunknownCommand()')
    run.click()
    expect(page.get_by_text('unknownCommand', exact=False).last).to_be_visible()
    assert annotations_count() == 0
    source.fill('createRectangleAnnotation(10, 10, 20, 20)')
    with page.expect_response(lambda r: r.request.method == 'POST' and r.url.endswith('/annotations')) as reply:
        run.click()
    assert reply.value.ok and annotations_count() == 1
    page.locator('.fx-window button[aria-label="Close"]').last.click()
    command('Edit', 'Undo annotation edit')
    page.wait_for_function("async () => !(await (await fetch('/api/slide/0/annotations')).json()).annotations.length")
    command('Edit', 'Redo annotation edit')
    page.wait_for_function("async () => (await (await fetch('/api/slide/0/annotations')).json()).annotations.length === 1")
    page.reload(wait_until='networkidle')
    expect(page).to_have_title(re.compile(r'cells\.ome\.tif'))
    assert annotations_count() == 1
    command('File', 'Save all')
    page.wait_for_function("async () => (await (await fetch('/api/slide/0/annotations')).json()).dirty === false")


def check_menus(page, has_slide):
    bar = page.locator('.qp-menubar')
    assert bar.locator('.qp-menu').all_text_contents() == list(MENUS)
    for name in MENUS:
        button = bar.get_by_role('menuitem', name=name, exact=True)
        button.click()
        popup = button.locator('..').get_by_role('menu')
        expect(popup).to_be_visible()
        expect(button).to_have_attribute('aria-expanded', 'true')
        commands = popup.locator('button')
        assert commands.count() > 0, f'{name}: popup has no commands'
        for command in commands.all():
            expect(command).to_be_visible()
            assert command.inner_text().strip(), f'{name}: unnamed command'
        if name == 'Analyze':
            detection = expect(popup.get_by_role('menuitem', name='Cell detection...'))
            if has_slide:
                detection.to_be_enabled()
            else:
                detection.to_be_disabled()
        if name == 'Help':
            expect(popup.get_by_role('menuitem', name='Keyboard shortcuts')).to_be_enabled()
        page.keyboard.press('Escape')
        expect(popup).to_have_count(0)
        expect(button).to_have_attribute('aria-expanded', 'false')
        expect(button).to_be_focused()
        # Keyboard opens the popup and focuses an enabled command when present.
        button.press('ArrowDown')
        expect(popup).to_be_visible()
        enabled = popup.locator('button:enabled')
        if enabled.count():
            expect(enabled.first).to_be_focused()
            page.keyboard.press('End')
            expect(enabled.last).to_be_focused()
            page.keyboard.press('Home')
            expect(enabled.first).to_be_focused()
        page.keyboard.press('Escape')
        expect(popup).to_have_count(0)
    # Arrow navigation switches open menus and focus without invoking commands.
    file_button = bar.get_by_role('menuitem', name='File', exact=True)
    file_button.focus()
    page.keyboard.press('Enter')
    page.keyboard.press('ArrowRight')
    edit = bar.get_by_role('menuitem', name='Edit', exact=True)
    expect(edit).to_be_focused()
    expect(edit.locator('..').get_by_role('menu')).to_be_visible()
    page.keyboard.press('Escape')


if __name__ == '__main__':
    main()
