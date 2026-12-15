#!/usr/bin/env python3
"""Build the two stable desktop archives from this checkout on an Apple Silicon Mac.

The pinned QuPath distributions supply platform-specific JDKs, JavaFX, native
dependencies and launchers. All ten first-party application jars and the native
Rust engine come from this checkout. Only version.json and its two archives ship.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / 'build/install/QuPath/lib'
NATIVE = ROOT / 'qupath-rust-core/target'
VERSION = '0.3.1'
BASE = 'https://github.com/qupath/qupath/releases/download/v0.7.0/QuPath-v0.7.0-'
SOURCES = {
    'Mac-arm64.pkg': '955c4cdaa239610feccd4d315a09df5bb13835407766009a56585f9504b9b2e1',
    'Windows.zip': '5839743281d11eca1ac55c87ddcf92c89a30cba7ba2060f162036b0514b1e30c',
}
MODULES = ('qupath', 'qupath-app', 'qupath-core', 'qupath-core-processing', 'qupath-gui-fx',
           'qupath-extension-bioformats', 'qupath-extension-openslide', 'qupath-extension-processing',
           'qupath-extension-script-editor', 'qupath-extension-svg')


def run(*args, cwd=ROOT, **kwargs):
    subprocess.run(args, cwd=cwd, check=True, **kwargs)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def upstream(cache, filename):
    source = cache / filename
    if not source.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            part = Path(tmp) / filename
            run('curl', '-fsSL', '--retry', '3', BASE + filename, '-o', part)
            if digest(part) != SOURCES[filename]:
                raise ValueError(f'Unexpected upstream checksum for {filename}')
            part.replace(source)
    if digest(source) != SOURCES[filename]:
        raise ValueError(f'Invalid cached upstream file: {source}')
    return source


def populate(app, native, meta):
    for module in MODULES:
        jar = module + '-0.7.0.jar'
        if not (app / jar).is_file():
            raise ValueError(f'Upstream image is missing {jar}')
        shutil.copyfile(LIB / jar, app / jar)
        doc = Path('docs') / (module + '-0.7.0-javadoc.jar')
        if (LIB / doc).is_file():
            shutil.copyfile(LIB / doc, app / doc)
    shutil.copy2(native, app / native.name)
    shutil.copyfile(ROOT / 'LICENSE', app / 'LICENSE')
    (app / 'qupath-rust-version.json').write_text(json.dumps(meta, indent=2) + '\n')
    for cfg in app.glob('*.cfg'):
        config = cfg.read_text()
        if 'app.mainclass=qupath.QuPath' not in config or 'ALL-UNNAMED' not in config:
            raise ValueError(f'Unexpected launcher configuration: {cfg}')
        # These distributions load JavaFX on the classpath. Module-specific flags
        # only emit warnings, while ALL-UNNAMED covers JavaFX and the native bridge.
        for option, target in (
            ('--add-opens', 'javafx.graphics/com.sun.javafx.css=ALL-UNNAMED'),
            ('--add-opens', 'javafx.base/com.sun.javafx.event=ALL-UNNAMED'),
            ('--enable-native-access', 'javafx.graphics,javafx.media,javafx.web'),
        ):
            config = config.replace(f'java-options={option}\njava-options={target}\n', '')
        # jpackage resolves $APPDIR, so user.dir never selects another engine.
        config += f'\njava-options=-Dqupath.rust.lib=$APPDIR/{native.name}\n'
        cfg.write_text(config)
        for module in MODULES:
            if f'app.classpath=$APPDIR/{module}-0.7.0.jar' not in config.replace('\\', '/'):
                raise ValueError(f'{cfg} does not include {module}')


def mac(work, cache, meta):
    tree = work / 'expanded'
    run('pkgutil', '--expand-full', upstream(cache, 'Mac-arm64.pkg'), tree)
    bundle = work / 'QuPath-Rust.app'
    (tree / 'QuPath-0.7.0-arm64-app.pkg/Payload/QuPath-0.7.0-arm64.app').rename(bundle)
    contents = bundle / 'Contents'
    app = contents / 'app'
    plist = contents / 'Info.plist'
    info = plistlib.loads(plist.read_bytes())
    original = info['CFBundleExecutable']
    (contents / 'MacOS' / original).rename(contents / 'MacOS/QuPath-Rust')
    (app / (original + '.cfg')).rename(app / 'QuPath-Rust.cfg')
    shutil.copyfile(ROOT / 'jpackage/macosx/QuPath.icns', contents / 'Resources' / info['CFBundleIconFile'])
    info.update(CFBundleName='QuPath-Rust', CFBundleExecutable='QuPath-Rust',
                CFBundleIdentifier='io.github.pkheisig.QuPath-Rust',
                CFBundleShortVersionString=VERSION, CFBundleVersion=VERSION)
    plist.write_bytes(plistlib.dumps(info))
    populate(app, NATIVE / 'release/libqupath_rust_core.dylib', meta)
    run('codesign', '--force', '--deep', '--sign', '-', bundle)
    run('codesign', '--verify', '--strict', '--deep', bundle)
    archive = work / 'QuPath-Rust-darwin-arm64.tar.gz'
    run('tar', '-czf', archive, bundle.name, cwd=work, env=dict(os.environ, COPYFILE_DISABLE='1'))
    return archive


def windows(work, cache, meta):
    root = work / 'QuPath-Rust'
    with zipfile.ZipFile(upstream(cache, 'Windows.zip')) as z:
        z.extractall(root)
    app = root / 'app'
    # Both legacy Java and standalone updaters need to be able to relaunch.
    shutil.copyfile(root / 'QuPath-0.7.0.exe', root / 'QuPath-Rust.exe')
    shutil.copyfile(app / 'QuPath-0.7.0.cfg', app / 'QuPath-Rust.cfg')
    # The standalone updater reads the root icon, the Java updater reads app/.
    for directory in (root, app):
        shutil.copyfile(ROOT / 'jpackage/windows/QuPath.ico', directory / 'QuPath-Rust.ico')
    populate(app, NATIVE / 'x86_64-pc-windows-msvc/release/qupath_rust_core.dll', meta)
    archive = work / 'QuPath-Rust-windows-x64.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path in sorted(root.rglob('*')):
            if path.is_file():
                z.write(path, path.relative_to(work))
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--offline', action='store_true', help='Use cached Gradle dependencies')
    parser.add_argument('--candidate', action='store_true', help='Build a local test package, never for publishing')
    args = parser.parse_args()
    out, cache = args.output.resolve(), args.cache.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('Choose an empty output directory')
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    commit = git('rev-parse', 'HEAD')
    def check_release():
        if not args.candidate and (git('status', '--porcelain') or git('rev-parse', 'origin/main') != commit
                                   or git('rev-parse', 'HEAD') != commit):
            parser.error('Stable builds require a clean checkout of origin/main')
    check_release()
    run('./gradlew', '--no-daemon', '--max-workers=3', 'installDist', *(['--offline'] if args.offline else []))
    run('cargo', 'xwin', 'build', '--locked', '--release', '--target', 'x86_64-pc-windows-msvc',
        cwd=ROOT / 'qupath-rust-core')
    meta = dict(version=VERSION, branch='candidate' if args.candidate else 'main', commit=commit[:10],
                built_at=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        archives = [make(Path(tmp), cache, meta) for make in (mac, windows)]
        check_release()
        meta['artifacts'] = {p.name: dict(sha256=digest(p), size=p.stat().st_size) for p in archives}
        for path in archives:
            path.replace(out / path.name)
        (out / 'version.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
