// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # TCP Transport
//!
//! Connects to TCP endpoints and accepts incoming connections.
//!
//! With the `tls` feature, [`TcpTransport::accept_tls`] accepts encrypted
//! connections. TCP byte streams, table readers and table writers provide
//! `connect_tls` constructors for outgoing TLS connections.

use std::io;

use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{TcpListener, TcpStream, ToSocketAddrs};

use crate::traits::transport::Transport;

/// TCP implementation of [`Transport`].
///
/// Establishes plaintext connections through the [`Transport`] contract, and
/// accepts TLS connections through [`TcpTransport::accept_tls`].
pub struct TcpTransport;

impl TcpTransport {
    /// Connect to a listening TCP endpoint and return the connection's halves.
    pub async fn connect(
        addr: impl ToSocketAddrs,
    ) -> io::Result<(OwnedReadHalf, OwnedWriteHalf)> {
        Ok(TcpStream::connect(addr).await?.into_split())
    }

    /// Bind a TCP endpoint and return its listener.
    pub async fn bind(addr: impl ToSocketAddrs) -> io::Result<TcpListener> {
        TcpListener::bind(addr).await
    }

    /// Accept the next inbound connection and return its halves.
    pub async fn accept(listener: &TcpListener) -> io::Result<(OwnedReadHalf, OwnedWriteHalf)> {
        let (stream, _) = listener.accept().await?;
        Ok(stream.into_split())
    }

    /// Accept a TCP connection, perform the server-side TLS handshake with
    /// the supplied `rustls::ServerConfig`, and return the stream's read and
    /// write halves.
    ///
    /// Returns an error if accepting the connection or completing the TLS
    /// handshake fails.
    #[cfg(feature = "tls")]
    pub async fn accept_tls(
        listener: &TcpListener,
        config: std::sync::Arc<tokio_rustls::rustls::ServerConfig>,
    ) -> io::Result<(
        tokio::io::ReadHalf<tokio_rustls::server::TlsStream<TcpStream>>,
        tokio::io::WriteHalf<tokio_rustls::server::TlsStream<TcpStream>>,
    )> {
        let (tcp, _) = listener.accept().await?;
        let acceptor = tokio_rustls::TlsAcceptor::from(config);
        let tls = acceptor.accept(tcp).await?;
        Ok(tokio::io::split(tls))
    }
}

impl Transport for TcpTransport {
    type Endpoint = str;
    type Listener = TcpListener;
    type Read = OwnedReadHalf;
    type Write = OwnedWriteHalf;

    async fn connect(endpoint: &str) -> io::Result<(OwnedReadHalf, OwnedWriteHalf)> {
        TcpTransport::connect(endpoint).await
    }

    async fn bind(endpoint: &str) -> io::Result<TcpListener> {
        TcpTransport::bind(endpoint).await
    }

    async fn accept(listener: &TcpListener) -> io::Result<(OwnedReadHalf, OwnedWriteHalf)> {
        TcpTransport::accept(listener).await
    }
}
