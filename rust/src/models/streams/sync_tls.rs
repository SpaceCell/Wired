// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # Synchronous TLS stream halves
//!
//! Blocking read and write halves over one TLS connection on a
//! `std::net::TcpStream`, for the sync transports that run on a dedicated
//! thread without an async runtime.
//!
//! `rustls` is a sync library and its `StreamOwned` provides a single
//! blocking stream. The sync WebSocket readers and writers work on separate
//! read and write halves, as `tokio::io::split` provides for the async
//! transports. [`split`] produces those halves from an established
//! connection.
//!
//! ## Details
//! - Both halves hold the `rustls::Connection` behind one mutex and their own
//!   handle to the socket, obtained through `TcpStream::try_clone`.
//! - The read half waits on the socket without the lock, then feeds the
//!   received bytes to the connection under the lock. A blocked read
//!   therefore does not hold up writes from another thread.
//! - Socket writes happen under the lock, which keeps TLS records from the
//!   two halves whole and in order. TLS messages produced by reads, such as
//!   alerts and key update responses, go out through the read half.
//! - Dropping the write half sends `close_notify` to the peer.
//! - Errors from `rustls`, including certificate and server name
//!   verification failures, are returned as `io::ErrorKind::InvalidData`.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex, MutexGuard};

use tokio_rustls::rustls::Connection;

/// Size of the socket read buffer of [`SyncTlsReadHalf`], one maximum TLS
/// record with its header and expansion.
const TLS_READ_BUFFER: usize = 16 * 1024 + 2048;

/// Read half of a sync TLS connection, produced by [`split`].
pub struct SyncTlsReadHalf {
    conn: Arc<Mutex<Connection>>,
    tcp: TcpStream,
    buf: Box<[u8]>,
    /// Range of `buf` received from the socket and not yet passed to the
    /// connection.
    pending: (usize, usize),
}

/// Write half of a sync TLS connection, produced by [`split`].
pub struct SyncTlsWriteHalf {
    conn: Arc<Mutex<Connection>>,
    tcp: TcpStream,
}

/// Split an established TLS connection on `tcp` into read and write halves.
///
/// Any handshake still outstanding completes on the first read or write.
/// Plaintext the connection has already received stays available to the read
/// half.
pub fn split(
    conn: impl Into<Connection>,
    tcp: TcpStream,
) -> io::Result<(SyncTlsReadHalf, SyncTlsWriteHalf)> {
    let conn = Arc::new(Mutex::new(conn.into()));
    let write_tcp = tcp.try_clone()?;
    let read_half = SyncTlsReadHalf {
        conn: conn.clone(),
        tcp,
        buf: vec![0u8; TLS_READ_BUFFER].into_boxed_slice(),
        pending: (0, 0),
    };
    let write_half = SyncTlsWriteHalf {
        conn,
        tcp: write_tcp,
    };
    Ok((read_half, write_half))
}

impl Read for SyncTlsReadHalf {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            {
                let mut conn = lock(&self.conn)?;
                match conn.reader().read(out) {
                    Ok(n) => return Ok(n),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                    Err(e) => return Err(e),
                }
                // Pass at most one call's worth of pending bytes to the
                // connection per round. The connection's plaintext is empty
                // here, which keeps it within the received plaintext limit.
                let (start, end) = self.pending;
                if start < end {
                    let mut slice = &self.buf[start..end];
                    let consumed = conn.read_tls(&mut slice)?;
                    self.pending.0 += consumed;
                    process(&mut conn, &self.tcp)?;
                    continue;
                }
            }
            // Wait on the socket without the lock.
            let n = loop {
                match (&self.tcp).read(&mut self.buf) {
                    Ok(n) => break n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            };
            let mut conn = lock(&self.conn)?;
            if n == 0 {
                // Record the end of the socket. The next round returns `Ok(0)`
                // after `close_notify`, or `UnexpectedEof` without one.
                conn.read_tls(&mut io::empty())?;
                process(&mut conn, &self.tcp)?;
            } else {
                self.pending = (0, n);
            }
        }
    }
}

impl Write for SyncTlsWriteHalf {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut conn = lock(&self.conn)?;
        let n = conn.writer().write(buf)?;
        send_pending(&mut conn, &self.tcp)?;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut conn = lock(&self.conn)?;
        conn.writer().flush()?;
        send_pending(&mut conn, &self.tcp)?;
        (&self.tcp).flush()
    }
}

impl Drop for SyncTlsWriteHalf {
    fn drop(&mut self) {
        if let Ok(mut conn) = lock(&self.conn) {
            conn.send_close_notify();
            // The peer may already have closed the connection.
            let _ = send_pending(&mut conn, &self.tcp);
        }
    }
}

/// Lock the shared connection, reporting a poisoned lock as an I/O error.
fn lock(conn: &Mutex<Connection>) -> io::Result<MutexGuard<'_, Connection>> {
    conn.lock()
        .map_err(|_| io::Error::other("TLS connection lock poisoned by a panicked thread"))
}

/// Process the TLS bytes passed to the connection, then send the messages
/// processing produced. On a protocol or verification failure, the alert for
/// the peer is sent before the error returns.
fn process(conn: &mut Connection, tcp: &TcpStream) -> io::Result<()> {
    if let Err(e) = conn.process_new_packets() {
        let _ = send_pending(conn, tcp);
        return Err(io::Error::new(io::ErrorKind::InvalidData, e));
    }
    send_pending(conn, tcp)
}

/// Write every TLS message the connection has queued to the socket.
fn send_pending(conn: &mut Connection, mut tcp: &TcpStream) -> io::Result<()> {
    while conn.wants_write() {
        conn.write_tls(&mut tcp)?;
    }
    Ok(())
}
