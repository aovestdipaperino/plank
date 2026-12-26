// Copyright (c) 2026 Enzo Lombardi
// SPDX-License-Identifier: MIT

//! Embedded obscura headless-browser transport for the web tools.
//!
//! With the `use_obscura` feature (default) the `google_search` and
//! `visit_page` tools fetch pages through the obscura headless browser
//! (`refs/obscura` submodule) statically linked into the plank binary — no
//! external Chrome and no separate obscura binary. Obscura's async API is
//! driven from plank's synchronous tool code by a small current-thread tokio
//! runtime created per fetch; the browser itself is cached per session so
//! cookies and per-site state survive across tool calls.
//!
//! Only the transport changes: the fetched HTML flows into the same pure-Rust
//! extraction and rendering code in [`crate::tools::web`], so the
//! model-visible output formats are unchanged.

use std::sync::Mutex;

/// Milliseconds obscura waits for the page network to settle after load.
const SETTLE_MS: u64 = 2_000;

/// Session-cached browser instance (obscura pages are cheap; the browser
/// carries the cookie jar and stealth state worth keeping warm).
static BROWSER: Mutex<Option<obscura::Browser>> = Mutex::new(None);

/// Enables localhost and private-network fetches in the embedded obscura
/// browser (`OBSCURA_ALLOW_PRIVATE_NETWORK=1`) unless the caller has already
/// set `OBSCURA_ALLOW_PRIVATE_NETWORK` in the environment.
///
/// Obscura enables an SSRF gate by default that blocks `localhost`,
/// `127.0.0.0/8`, `::1`, and private IPs in both navigation (`obscura-net`)
/// and in-page JS `fetch()` (`obscura-js`). Coding agents routinely inspect
/// local dev servers via `visit_page`, so plank turns this on at startup;
/// setting `OBSCURA_ALLOW_PRIVATE_NETWORK=0` in the environment opts back out.
///
/// # Safety
///
/// Sets an environment variable, so it must run before plank starts a
/// thread: at the top of `main`.
pub unsafe fn allow_local_network() {
    if std::env::var_os("OBSCURA_ALLOW_PRIVATE_NETWORK").is_some() {
        return;
    }
    // SAFETY: the caller guarantees no other thread is running.
    unsafe { std::env::set_var("OBSCURA_ALLOW_PRIVATE_NETWORK", "1") };
}

/// Fetches `url` in the embedded headless browser and returns the page HTML
/// after JavaScript has run and the network has settled.
///
/// # Errors
///
/// Returns a message when the runtime, browser, or navigation fails.
///
/// # Panics
///
/// Panics if the internal browser cache mutex is poisoned.
pub fn fetch(url: &str) -> Result<String, String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to start async runtime: {e}"))?;
    let mut guard = BROWSER.lock().expect("obscura browser mutex poisoned");
    if guard.is_none() {
        *guard = Some(
            obscura::Browser::builder()
                .stealth(true)
                .build()
                .map_err(|e| format!("failed to start obscura browser: {e}"))?,
        );
    }
    let browser = guard.as_ref().expect("browser was just set");
    rt.block_on(async {
        let mut page = browser
            .new_page()
            .await
            .map_err(|e| format!("failed to open page: {e}"))?;
        page.goto(url)
            .await
            .map_err(|e| format!("failed to load {url}: {e}"))?;
        page.settle(SETTLE_MS).await;
        Ok(page.content())
    })
}

#[cfg(test)]
mod tests {
    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;

    /// Serves `count` minimal HTTP/1.1 HTML responses on `127.0.0.1:0` and
    /// returns the bound port and join handle.
    fn spawn_local_html_server(count: usize) -> (u16, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().expect("local_addr").port();
        let handle = std::thread::spawn(move || {
            let body = "<html><head><title>Local</title></head><body><h1>Hello localhost</h1></body></html>";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            for _ in 0..count {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });
        (port, handle)
    }

    /// Verifies that after [`super::allow_local_network`] runs, the embedded
    /// browser can fetch both `127.0.0.1` and `localhost` URLs instead of
    /// tripping obscura's default SSRF gate.
    #[test]
    fn fetches_localhost_page() {
        // SAFETY: only this test sets OBSCURA_ALLOW_PRIVATE_NETWORK in this
        // module, and obscura's env check is read-only.
        unsafe { super::allow_local_network() };
        let (port, server) = spawn_local_html_server(2);

        let ip_html = super::fetch(&format!("http://127.0.0.1:{port}/")).expect("fetch 127.0.0.1");
        assert!(ip_html.contains("Hello localhost"), "{ip_html}");

        let host_html =
            super::fetch(&format!("http://localhost:{port}/")).expect("fetch localhost");
        assert!(host_html.contains("Hello localhost"), "{host_html}");

        server.join().expect("server thread");
    }

    /// Loads a real page through the embedded browser, JavaScript engine
    /// included. Needs the network, so it runs only with `--ignored`: the
    /// check that obscura works at runtime on a new OS, not just that it
    /// builds.
    #[test]
    #[ignore = "needs the network"]
    fn fetches_and_renders_a_real_page() {
        let html = super::fetch("https://example.com/").expect("fetch");
        assert!(html.contains("Example Domain"), "{html}");
    }
}
