import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import './styles.css';
import './qupath.css';

if (/Mac/.test(navigator.platform) && !new URLSearchParams(location.search).has('win')) {
  document.documentElement.classList.add('is-mac');
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
