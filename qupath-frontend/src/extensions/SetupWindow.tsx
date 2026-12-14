import { useEffect } from 'react';
import { FxWindow } from '../components/FxWindow';
import { useStore } from '../state/store';
import { formatShortPath } from './logic';
import {
  clearExtensionApp,
  closeExtWindow,
  launchImageJ,
  openInClassic,
  pickExtensionApp,
  pickImageJPluginsDir,
  refreshExtensionsStatus,
  useExtStore,
} from './store';

export function SetupWindow() {
  const status = useExtStore((s) => s.status);
  const loading = useExtStore((s) => s.loading);
  const busy = useExtStore((s) => s.busyAction !== null);
  const hasProject = useStore((s) => !!s.project);

  useEffect(() => {
    void refreshExtensionsStatus(true);
  }, []);

  const classic = status?.classic_qupath;
  const imagej = status?.imagej;
  const pickerOk = status?.native_picker_available ?? true;

  return (
    <FxWindow
      title="External tools"
      onClose={() => closeExtWindow('setup')}
      width={460}
      initial={{ x: Math.max(80, Math.round((window.innerWidth - 460) / 2)), y: 90 }}
      resizable={false}
    >
      <div className="fx-dialog-body">
        <div className="ext-section">
          <div className="ext-section-head">
            <span className="ext-section-title">Classic Java QuPath</span>
            <div className="fx-button-row">
              {classic?.installed && (
                <button
                  type="button"
                  className="fx-btn fx-btn-sm"
                  disabled={busy}
                  onClick={() => void openInClassic(hasProject ? 'project' : 'launch')}
                >
                  {hasProject ? 'Open project' : 'Launch'}
                </button>
              )}
              {classic?.configured_path && (
                <button
                  type="button"
                  className="fx-btn fx-btn-sm"
                  disabled={busy}
                  onClick={() => void clearExtensionApp('classic_qupath')}
                >
                  Clear
                </button>
              )}
            </div>
          </div>

          <div className="ext-path-row">
            <input
              type="text"
              className="fx-text"
              readOnly
              value={formatShortPath(classic?.path)}
              aria-label="Classic Java QuPath path"
              title={classic?.path ?? undefined}
            />
            <button
              type="button"
              className="fx-btn"
              disabled={busy || !pickerOk}
              onClick={() => void pickExtensionApp('classic_qupath')}
            >
              Browse...
            </button>
          </div>

          {!classic?.installed && (
            <p className="ext-setup-hint">
              {status?.setup_hints.classic_hint ?? 'Install Classic Java QuPath and select it with Browse.'}{' '}
              <code>{status?.setup_hints.classic_url ?? 'https://qupath.github.io'}</code>
            </p>
          )}
        </div>

        <hr className="ext-divider" />

        <div className="ext-section">
          <div className="ext-section-head">
            <span className="ext-section-title">ImageJ / Fiji</span>
            <div className="fx-button-row">
              {imagej?.installed && (
                <button
                  type="button"
                  className="fx-btn fx-btn-sm"
                  disabled={busy}
                  onClick={() => void launchImageJ()}
                >
                  Launch
                </button>
              )}
              {imagej?.configured_path && (
                <button
                  type="button"
                  className="fx-btn fx-btn-sm"
                  disabled={busy}
                  onClick={() => void clearExtensionApp('imagej')}
                >
                  Clear
                </button>
              )}
            </div>
          </div>

          <div className="ext-path-row">
            <input
              type="text"
              className="fx-text"
              readOnly
              value={formatShortPath(imagej?.path)}
              aria-label="ImageJ or Fiji path"
              title={imagej?.path ?? undefined}
            />
            <button
              type="button"
              className="fx-btn"
              disabled={busy || !pickerOk}
              onClick={() => void pickExtensionApp('imagej')}
            >
              Browse...
            </button>
          </div>

          <div className="ext-path-row">
            <span className="ext-field-label">Plugins</span>
            <input
              type="text"
              className="fx-text"
              readOnly
              value={imagej?.plugins_dir ?? 'Default'}
              aria-label="ImageJ plugins directory"
              title={imagej?.plugins_dir ?? undefined}
            />
            <button
              type="button"
              className="fx-btn"
              disabled={busy || !pickerOk}
              onClick={() => void pickImageJPluginsDir()}
            >
              Browse...
            </button>
            {imagej?.plugins_dir_configured && (
              <button
                type="button"
                className="fx-btn fx-btn-sm"
                disabled={busy}
                onClick={() => void clearExtensionApp('plugins_dir')}
              >
                Clear
              </button>
            )}
          </div>

          {!imagej?.installed && (
            <p className="ext-setup-hint">
              {status?.setup_hints.imagej_hint ?? 'Install Fiji or ImageJ and select it with Browse.'}{' '}
              <code>{status?.setup_hints.imagej_url ?? 'https://fiji.sc'}</code>
            </p>
          )}
        </div>

        <div className="fx-button-row fx-end">
          <button
            type="button"
            className="fx-btn"
            disabled={loading || busy}
            onClick={() => void refreshExtensionsStatus(false)}
          >
            {loading ? 'Checking...' : 'Refresh'}
          </button>
          <button
            type="button"
            className="fx-btn fx-default"
            onClick={() => closeExtWindow('setup')}
          >
            Close
          </button>
        </div>
      </div>
    </FxWindow>
  );
}
