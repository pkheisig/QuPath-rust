// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial GPL-3.0 fork of QuPath v0.7.0)
// worker.js — Cloudflare Worker serving install.R and macOS/Windows installers from R2.

const DOWNLOAD_KEY = /^(?:QuPath-Rust-(?:darwin-arm64\.tar\.gz|darwin-x86_64\.tar\.gz|windows-x64\.zip|linux-x64\.tar\.gz)|version\.json)$/;

function baseHeaders(extra = {}) {
  return new Headers({
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    ...extra,
  });
}

async function serveR2Object(request, env, r2Key, contentType, disposition, cacheControl) {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response("Method not allowed", { status: 405 });
  }
  if (!env.DOWNLOADS) {
    return new Response("Not found", { status: 404 });
  }
  const object = await env.DOWNLOADS.get(r2Key);
  if (!object) {
    return new Response("Not found", { status: 404 });
  }
  const headers = baseHeaders({
    "Content-Type": contentType,
    "Content-Length": String(object.size),
    ETag: object.httpEtag,
    "Cache-Control": cacheControl,
  });
  if (disposition) {
    headers.set("Content-Disposition", disposition);
  }
  if (r2Key === "downloads/version.json") {
    headers.set("Access-Control-Allow-Origin", "*");
  }
  if (request.headers.get("If-None-Match") === object.httpEtag) {
    return new Response(null, { status: 304, headers });
  }
  return new Response(request.method === "HEAD" ? null : object.body, { headers });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const pathname = url.pathname;

    if (pathname === "/install.R") {
      return serveR2Object(
        request,
        env,
        "downloads/install.R",
        "text/plain; charset=utf-8",
        null,
        "no-cache"
      );
    }

    if (pathname.startsWith("/downloads/")) {
      let decoded;
      try {
        decoded = decodeURIComponent(pathname.slice("/downloads/".length));
      } catch {
        return new Response("Not found", { status: 404 });
      }
      if (!DOWNLOAD_KEY.test(decoded)) {
        return new Response("Not found", { status: 404 });
      }
      const isJson = decoded === "version.json";
      const contentType = isJson
        ? "application/json; charset=utf-8"
        : decoded.endsWith(".zip")
          ? "application/zip"
          : "application/gzip";
      const disposition = isJson ? null : `attachment; filename="${decoded}"`;
      const cacheControl = isJson ? "no-store" : "no-cache";
      return serveR2Object(request, env, `downloads/${decoded}`, contentType, disposition, cacheControl);
    }

    if (pathname === "/" || pathname === "/index.html") {
      const origin = url.origin;
      const text = [
        "QuPath-Rust (Unofficial GPL-3.0 Fork of QuPath v0.7.0 with Native Rust Engine)",
        "Not affiliated with or endorsed by the QuPath team or the University of Edinburgh.",
        "For research use only — not intended for clinical or diagnostic use.",
        "",
        "Source code (GPL-3.0-or-later): https://github.com/pkheisig/QuPath-rust",
        "Upstream QuPath:                https://github.com/qupath/qupath",
        "",
        "One-line installer (macOS Apple Silicon & Windows x64, no admin rights required):",
        "",
        `  In R / RStudio:  source("${origin}/install.R")`,
        `  In Terminal:     Rscript -e "source('${origin}/install.R')"`,
        "",
        "Direct downloads:",
        `  macOS (Apple Silicon): ${origin}/downloads/QuPath-Rust-darwin-arm64.tar.gz`,
        `  Windows (x64):         ${origin}/downloads/QuPath-Rust-windows-x64.zip`,
        `  Manifest:              ${origin}/downloads/version.json`,
        "",
      ].join("\n");
      return new Response(text, {
        headers: baseHeaders({
          "Content-Type": "text/plain; charset=utf-8",
          "Cache-Control": "no-cache",
        }),
      });
    }

    return new Response("Not found", { status: 404 });
  },
};
