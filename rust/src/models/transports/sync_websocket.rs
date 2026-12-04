// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # Synchronous WebSocket Transport
//!
//! Blocking counterpart of [`WebSocketTransport`] over `std::net`, for
//! readers and writers that run on a dedicated thread without an async runtime.
//!
//! Connection establishment for WebSocket in both peer roles, over
//! plaintext `ws://` or, with the `tls` feature, TLS through `rustls`. After
//! the HTTP upgrade handshake, the plaintext halves are `TcpStream` handles
//! to the same connection, obtained through `TcpStream::try_clone`, and the
//! TLS halves are the [`SyncTlsReadHalf`] and [`SyncTlsWriteHalf`] of one
//! TLS connection. They exchange WebSocket frames through [`SyncWsRead`] and
//! [`SyncWsWrite`] in the layer above.
//!
//! The connecting peer runs the client upgrade with the request text and
//! response checks of the async transport, reading the response
//! byte-precisely, which leaves frames a fast server sends straight after its
//! `101 Switching Protocols` response in the socket for the frame parser.
//! The accepting peer runs the sync server handshake of `tungstenite`.
//!
//! [`WebSocketTransport`]: crate::models::transports::websocket::WebSocketTransport
//! [`SyncWsRead`]: crate::models::streams::sync_websocket::SyncWsRead
//! [`SyncWsWrite`]: crate::models::streams::sync_websocket::SyncWsWrite
//! [`SyncTlsReadHalf`]: crate::models::streams::sync_tls::SyncTlsReadHalf
//! [`SyncTlsWriteHalf`]: crate::models::streams::sync_tls::SyncTlsWriteHalf

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
#[cfg(feature = "tls")]
use std::sync::Arc;

use tokio_tungstenite::tungstenite::accept_hdr;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};

#[cfg(feature = "tls")]
use rustls_pki_types::ServerName;
#[cfg(feature = "tls")]
use tokio_rustls::rustls::{ClientConfig, ClientConnection, ServerConfig, ServerConnection, StreamOwned};

#[cfg(feature = "tls")]
use crate::models::streams::sync_tls::{self, SyncTlsReadHalf, SyncTlsWriteHalf};
#[cfg(feature = "tls")]
use crate::models::transports::websocket::host_of;
use crate::models::transports::websocket::{
    check_handshake_response, handshake_closed, handshake_request, handshake_response_complete,
    split_url,
};

/// Blocking WebSocket transport over `std::net`.
pub struct SyncWebSocketTransport;

impl SyncWebSocketTransport {
    /// Connect to a listening `ws://` URL, run the client upgrade
    /// handshake, and return the post-handshake read and write halves.
    ///
    /// Returns `io::ErrorKind::InvalidInput` for `wss://` URLs, which connect
    /// through [`Self::connect_tls`].
    pub fn connect(url: &str) -> io::Result<(TcpStream, TcpStream)> {
        if url.starts_with("wss://") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "wss endpoints go through connect_tls",
            ));
        }
        let (authority, path) = split_url(url);
        let mut tcp = TcpStream::connect(authority)?;
        client_handshake(&mut tcp, authority, path)?;
        let write_half = tcp.try_clone()?;
        Ok((tcp, write_half))
    }

    /// Connect to a listening `wss://` URL, run the TLS handshake with the
    /// supplied `rustls::ClientConfig`, run the client upgrade handshake over
    /// it, and return the post-handshake read and write halves.
    ///
    /// The server name verified against the certificate is the URL's host.
    /// The caller controls the verifier and root store through their config,
    /// and no default root store is bundled. Certificate and server name
    /// verification failures return `io::ErrorKind::InvalidData`.
    #[cfg(feature = "tls")]
    pub fn connect_tls(
        url: &str,
        config: Arc<ClientConfig>,
    ) -> io::Result<(SyncTlsReadHalf, SyncTlsWriteHalf)> {
        let (authority, path) = split_url(url);
        let server_name = ServerName::try_from(host_of(authority).to_string())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let conn = ClientConnection::new(config, server_name)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let tcp = TcpStream::connect(authority)?;
        let mut tls = StreamOwned::new(conn, tcp);
        client_handshake(&mut tls, authority, path)?;
        let StreamOwned { conn, sock } = tls;
        sync_tls::split(conn, sock)
    }

    /// Bind the URL's authority and return the listener.
    pub fn bind(url: &str) -> io::Result<TcpListener> {
        let (authority, _path) = split_url(url);
        TcpListener::bind(authority)
    }

    /// Accept the next inbound connection, run the server upgrade
    /// handshake, and return the request path with the post-handshake read
    /// and write halves.
    ///
    /// The path is returned as written in the request, for example `/prices`.
    pub fn accept(listener: &TcpListener) -> io::Result<(String, TcpStream, TcpStream)> {
        let (tcp, _) = listener.accept()?;
        let mut path = String::new();
        let ws_stream = accept_hdr(tcp, |request: &Request, response: Response| {
            path = request.uri().path().to_string();
            Ok(response)
        })
        .map_err(|e| io::Error::other(e.to_string()))?;
        let tcp = ws_stream.into_inner();
        let write_half = tcp.try_clone()?;
        Ok((path, tcp, write_half))
    }

    /// Accept the next inbound connection, terminate TLS with the supplied
    /// `rustls::ServerConfig`, run the server upgrade handshake over it, and
    /// return the request path with the post-handshake read and write halves.
    ///
    /// Peers that do not complete the TLS handshake, including plaintext
    /// clients, return `io::ErrorKind::InvalidData`.
    #[cfg(feature = "tls")]
    pub fn accept_tls(
        listener: &TcpListener,
        config: Arc<ServerConfig>,
    ) -> io::Result<(String, SyncTlsReadHalf, SyncTlsWriteHalf)> {
        let (tcp, _) = listener.accept()?;
        let conn = ServerConnection::new(config)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let mut tls = StreamOwned::new(conn, tcp);
        // Complete the TLS handshake before the upgrade, which reports a
        // failed handshake as the I/O error it is.
        while tls.conn.is_handshaking() {
            tls.conn.complete_io(&mut tls.sock)?;
        }
        let mut path = String::new();
        let ws_stream = accept_hdr(tls, |request: &Request, response: Response| {
            path = request.uri().path().to_string();
            Ok(response)
        })
        .map_err(|e| io::Error::other(e.to_string()))?;
        let StreamOwned { conn, sock } = ws_stream.into_inner();
        let (read_half, write_half) = sync_tls::split(conn, sock)?;
        Ok((path, read_half, write_half))
    }
}

/// Run the client upgrade handshake on an established stream, reading
/// the response byte-precisely so early frames stay in the stream for
/// the frame parser.
fn client_handshake<S: Read + Write>(
    stream: &mut S,
    authority: &str,
    path: &str,
) -> io::Result<()> {
    let (request, key) = handshake_request(authority, path);
    stream.write_all(request.as_bytes())?;

    let mut response = Vec::with_capacity(256);
    let mut byte = [0u8; 1];
    while !handshake_response_complete(&response)? {
        match stream.read(&mut byte) {
            Ok(0) => return Err(handshake_closed()),
            Ok(_) => response.push(byte[0]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    check_handshake_response(&response, &key)
}
