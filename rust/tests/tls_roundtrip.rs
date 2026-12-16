// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! TLS integration tests using certificates issued by a test CA.
//!
//! The tests verify loopback connections, rejection of untrusted
//! certificates and incorrect server names, and rejection of plaintext
//! connections by TLS listeners.

#![cfg(all(feature = "tls", any(feature = "tcp", feature = "websocket", feature = "http")))]

use std::io;
use std::sync::Arc;

use lightstream::rustls::pki_types::{CertificateDer, PrivateKeyDer};
use lightstream::rustls::{ClientConfig, RootCertStore, ServerConfig};
use minarrow::{ArrowType, Field, Table, Vec64, fa_f64, fa_i64, tbl};
use std::sync::atomic::{AtomicUsize, Ordering};

use rcgen::{BasicConstraints, CertificateParams, DnType, IsCa, Issuer, KeyPair, KeyUsagePurpose};

/// Numbering for the test authorities, giving each one a distinct name.
static AUTHORITY_ID: AtomicUsize = AtomicUsize::new(0);

/// Table of `n_rows` rows with an `id` and a `value` column.
fn make_table(n_rows: usize) -> Table {
    tbl!(
        "quotes",
        fa_i64!("id", @vec64 (0..n_rows as i64).collect::<Vec64<i64>>()),
        fa_f64!("value", @vec64 (0..n_rows).map(|i| i as f64 * 0.5).collect::<Vec64<f64>>()),
    )
}

/// Schema of the tables from `make_table`.
fn table_schema() -> Vec<Field> {
    vec![
        Field::new("id", ArrowType::Int64, false, None),
        Field::new("value", ArrowType::Float64, false, None),
    ]
}

/// Asserts that each received table holds the columns `make_table` writes
/// for its expected row count.
fn assert_tables(tables: &[Table], expected_rows: &[usize]) {
    assert_eq!(tables.len(), expected_rows.len());
    for (table, &rows) in tables.iter().zip(expected_rows) {
        assert_eq!(table.cols, make_table(rows).cols);
    }
}

/// Test certificate authority issuing server certificates.
struct TestAuthority {
    cert: CertificateDer<'static>,
    issuer: Issuer<'static, KeyPair>,
}

impl TestAuthority {
    fn new() -> Self {
        let mut params = CertificateParams::new(Vec::new()).unwrap();
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let id = AUTHORITY_ID.fetch_add(1, Ordering::Relaxed);
        params
            .distinguished_name
            .push(DnType::CommonName, format!("Lightstream Test Authority {id}"));
        params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::DigitalSignature];
        let key = KeyPair::generate().unwrap();
        let cert = params.self_signed(&key).unwrap();
        Self {
            cert: cert.der().clone(),
            issuer: Issuer::new(params, key),
        }
    }

    /// Server configuration with a certificate for `name` issued by this
    /// authority, advertising `alpn`.
    fn server_config(&self, name: &str, alpn: &[&[u8]]) -> Arc<ServerConfig> {
        let params = CertificateParams::new(vec![name.to_string()]).unwrap();
        let key = KeyPair::generate().unwrap();
        let cert = params.signed_by(&key, &self.issuer).unwrap();
        let key_der = PrivateKeyDer::try_from(key.serialize_der()).unwrap();
        let mut config = ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(vec![cert.der().clone(), self.cert.clone()], key_der)
            .unwrap();
        config.alpn_protocols = alpn.iter().map(|p| p.to_vec()).collect();
        Arc::new(config)
    }

    /// Client configuration trusting this authority only, advertising `alpn`.
    fn client_config(&self, alpn: &[&[u8]]) -> Arc<ClientConfig> {
        let mut roots = RootCertStore::empty();
        roots.add(self.cert.clone()).unwrap();
        let mut config = ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth();
        config.alpn_protocols = alpn.iter().map(|p| p.to_vec()).collect();
        Arc::new(config)
    }
}

/// Assert a client-side certificate verification failure.
fn assert_rejected_certificate<T>(result: io::Result<T>, expected: &str) {
    let Err(e) = result else {
        panic!("expected the TLS handshake to fail");
    };
    assert_eq!(e.kind(), io::ErrorKind::InvalidData, "{e}");
    let text = e.to_string();
    assert!(text.contains("invalid peer certificate"), "{text}");
    assert!(text.contains(expected), "{text}");
}

const UNKNOWN_ISSUER: &str = "UnknownIssuer";
const WRONG_NAME: &str = "not valid for name";

#[cfg(feature = "tcp")]
mod tcp {
    use lightstream::models::readers::tcp::TcpTableReader;
    use lightstream::models::writers::tcp::TcpTableWriter;
    use lightstream::rustls_pki_types::ServerName;
    use lightstream::traits::transport_reader::IPCTransportReader;
    use lightstream::traits::transport_writer::IPCTransportWriter;
    use tokio::net::TcpListener;

    use super::*;

    fn localhost() -> ServerName<'static> {
        ServerName::try_from("localhost").unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_tcp_tls_accepting_writer_to_connecting_reader() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let mut writer =
                TcpTableWriter::accept_tls(&listener, server_config, table_schema(), None)
                    .await
                    .unwrap();
            writer.write_table(make_table(3), None).await.unwrap();
            writer.write_table(make_table(5), None).await.unwrap();
            writer.finish().await.unwrap();
        });

        let reader = TcpTableReader::connect_tls(addr, localhost(), ca.client_config(&[]), None)
            .await
            .unwrap();
        let tables = reader.read_all_tables().await.unwrap();
        assert_tables(&tables, &[3, 5]);
        server.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_tcp_tls_connecting_writer_to_accepting_reader() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let reader = TcpTableReader::accept_tls(&listener, server_config, None)
                .await
                .unwrap();
            let tables = reader.read_all_tables().await.unwrap();
            assert_tables(&tables, &[4]);
        });

        let mut writer = TcpTableWriter::connect_tls(
            addr,
            localhost(),
            ca.client_config(&[]),
            table_schema(),
            None,
        )
        .await
        .unwrap();
        writer.write_table(make_table(4), None).await.unwrap();
        writer.finish().await.unwrap();
        server.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_tcp_tls_rejects_untrusted_certificate() {
        let server_ca = TestAuthority::new();
        let client_ca = TestAuthority::new();
        let server_config = server_ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            TcpTableWriter::accept_tls(&listener, server_config, table_schema(), None)
                .await
                .is_err()
        });

        let result =
            TcpTableReader::connect_tls(addr, localhost(), client_ca.client_config(&[]), None)
                .await;
        assert_rejected_certificate(result, UNKNOWN_ISSUER);
        assert!(server.await.unwrap());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_tcp_tls_rejects_wrong_server_name() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            TcpTableWriter::accept_tls(&listener, server_config, table_schema(), None)
                .await
                .is_err()
        });

        let other = ServerName::try_from("other.example").unwrap();
        let result = TcpTableReader::connect_tls(addr, other, ca.client_config(&[]), None).await;
        assert_rejected_certificate(result, WRONG_NAME);
        assert!(server.await.unwrap());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_tcp_tls_listener_rejects_plaintext_client() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server =
            tokio::spawn(
                async move { TcpTableReader::accept_tls(&listener, server_config, None).await },
            );

        let mut writer = TcpTableWriter::connect(addr, table_schema(), None).await.unwrap();
        // The plaintext writes may fail once the listener closes the connection.
        let _ = writer.write_table(make_table(2), None).await;
        let _ = writer.finish().await;
        assert!(server.await.unwrap().is_err());
    }
}

#[cfg(feature = "websocket")]
mod websocket {
    use lightstream::enums::IPCMessageProtocol;
    use lightstream::models::readers::websocket::WebSocketTableReader;
    use lightstream::models::transports::websocket::WebSocketTransport;
    use lightstream::models::writers::websocket::WebSocketTableWriter;
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_wss_rejects_untrusted_certificate() {
        let server_ca = TestAuthority::new();
        let client_ca = TestAuthority::new();
        let server_config = server_ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = tokio::spawn(async move {
            WebSocketTransport::accept_tls(&listener, server_config)
                .await
                .is_err()
        });

        let url = format!("wss://localhost:{port}");
        let result =
            WebSocketTableReader::connect_tls(&url, client_ca.client_config(&[]), None).await;
        assert_rejected_certificate(result, UNKNOWN_ISSUER);
        assert!(server.await.unwrap());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_wss_rejects_wrong_server_name() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = tokio::spawn(async move {
            WebSocketTransport::accept_tls(&listener, server_config)
                .await
                .is_err()
        });

        // The certificate is issued for `localhost`, and the URL's host is the
        // loopback address.
        let url = format!("wss://127.0.0.1:{port}");
        let result = WebSocketTableWriter::connect_tls(&url, ca.client_config(&[]), table_schema(), None)
            .await;
        assert_rejected_certificate(result, WRONG_NAME);
        assert!(server.await.unwrap());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_wss_listener_rejects_plaintext_client() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = tokio::spawn(async move {
            WebSocketTransport::accept_tls(&listener, server_config).await
        });

        let client = WebSocketTransport::connect(&format!("ws://127.0.0.1:{port}")).await;
        assert!(client.is_err());
        assert!(server.await.unwrap().is_err());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_wss_connecting_writer_to_accepting_reader_with_authority() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = tokio::spawn(async move {
            let (_path, read_half, write_half) =
                WebSocketTransport::accept_tls(&listener, server_config).await.unwrap();
            let reader = WebSocketTableReader::from_halves(
                read_half,
                write_half,
                IPCMessageProtocol::Stream,
                None,
            );
            use lightstream::traits::transport_reader::IPCTransportReader;
            let tables = reader.read_all_tables().await.unwrap();
            assert_tables(&tables, &[6]);
        });

        let url = format!("wss://localhost:{port}");
        let mut writer =
            WebSocketTableWriter::connect_tls(&url, ca.client_config(&[]), table_schema(), None)
                .await
                .unwrap();
        use lightstream::traits::transport_writer::IPCTransportWriter;
        writer.write_table(make_table(6), None).await.unwrap();
        writer.finish().await.unwrap();
        server.await.unwrap();
    }
}

#[cfg(feature = "websocket")]
mod sync_websocket {
    use std::net::TcpListener;
    use std::thread;

    use lightstream::models::readers::sync_websocket::SyncWebSocketTableReader;
    use lightstream::models::transports::sync_websocket::SyncWebSocketTransport;
    use lightstream::models::writers::sync_websocket::SyncWebSocketTableWriter;

    use super::*;

    #[test]
    fn test_sync_wss_accepting_writer_to_connecting_reader() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = thread::spawn(move || {
            let mut writer =
                SyncWebSocketTableWriter::accept_tls(&listener, server_config, table_schema(), None)
                    .unwrap();
            writer.write_table(make_table(3), None).unwrap();
            writer.write_table(make_table(7), None).unwrap();
            writer.finish().unwrap();
        });

        let url = format!("wss://localhost:{port}");
        let reader = SyncWebSocketTableReader::connect_tls(&url, ca.client_config(&[]), None).unwrap();
        let tables = reader.read_all_tables().unwrap();
        assert_tables(&tables, &[3, 7]);
        server.join().unwrap();
    }

    #[test]
    fn test_sync_wss_connecting_writer_to_accepting_reader() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = thread::spawn(move || {
            let reader = SyncWebSocketTableReader::accept_tls(&listener, server_config, None).unwrap();
            let tables = reader.read_all_tables().unwrap();
            assert_tables(&tables, &[4, 2]);
        });

        let url = format!("wss://localhost:{port}/ingest");
        let mut writer =
            SyncWebSocketTableWriter::connect_tls(&url, ca.client_config(&[]), table_schema(), None)
                .unwrap();
        writer.write_table(make_table(4), None).unwrap();
        writer.write_table(make_table(2), None).unwrap();
        writer.finish().unwrap();
        server.join().unwrap();
    }

    #[test]
    fn test_sync_wss_large_tables_span_many_records() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = thread::spawn(move || {
            let reader = SyncWebSocketTableReader::accept_tls(&listener, server_config, None).unwrap();
            let tables = reader.read_all_tables().unwrap();
            assert_tables(&tables, &[200_000, 1, 150_000]);
            let ids = tables[2].cols[0].array.num().i64();
            assert_eq!(ids.data.as_slice()[149_999], 149_999);
        });

        let url = format!("wss://localhost:{port}");
        let mut writer =
            SyncWebSocketTableWriter::connect_tls(&url, ca.client_config(&[]), table_schema(), None)
                .unwrap();
        writer.write_table(make_table(200_000), None).unwrap();
        writer.write_table(make_table(1), None).unwrap();
        writer.write_table(make_table(150_000), None).unwrap();
        writer.finish().unwrap();
        server.join().unwrap();
    }

    #[test]
    fn test_sync_wss_accept_returns_the_request_path() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = thread::spawn(move || {
            let (path, _read, _write) =
                SyncWebSocketTransport::accept_tls(&listener, server_config).unwrap();
            path
        });

        let url = format!("wss://localhost:{port}/prices");
        let _halves = SyncWebSocketTransport::connect_tls(&url, ca.client_config(&[])).unwrap();
        assert_eq!(server.join().unwrap(), "/prices");
    }

    #[test]
    fn test_sync_wss_rejects_untrusted_certificate() {
        let server_ca = TestAuthority::new();
        let client_ca = TestAuthority::new();
        let server_config = server_ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server =
            thread::spawn(move || SyncWebSocketTransport::accept_tls(&listener, server_config).is_err());

        let url = format!("wss://localhost:{port}");
        let result = SyncWebSocketTableReader::connect_tls(&url, client_ca.client_config(&[]), None);
        assert_rejected_certificate(result, UNKNOWN_ISSUER);
        assert!(server.join().unwrap());
    }

    #[test]
    fn test_sync_wss_rejects_wrong_server_name() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server =
            thread::spawn(move || SyncWebSocketTransport::accept_tls(&listener, server_config).is_err());

        let url = format!("wss://127.0.0.1:{port}");
        let result =
            SyncWebSocketTableWriter::connect_tls(&url, ca.client_config(&[]), table_schema(), None);
        assert_rejected_certificate(result, WRONG_NAME);
        assert!(server.join().unwrap());
    }

    #[test]
    fn test_sync_wss_listener_rejects_plaintext_client() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = thread::spawn(move || {
            SyncWebSocketTableReader::accept_tls(&listener, server_config, None).is_err()
        });

        let client = SyncWebSocketTableWriter::connect(
            &format!("ws://127.0.0.1:{port}"),
            table_schema(),
            None,
        );
        assert!(client.is_err());
        assert!(server.join().unwrap());
    }

    #[test]
    fn test_sync_wss_interoperates_with_async_wss() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = thread::spawn(move || {
            let mut writer =
                SyncWebSocketTableWriter::accept_tls(&listener, server_config, table_schema(), None)
                    .unwrap();
            writer.write_table(make_table(9), None).unwrap();
            writer.finish().unwrap();
        });

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let tables = runtime.block_on(async {
            use lightstream::models::readers::websocket::WebSocketTableReader;
            use lightstream::traits::transport_reader::IPCTransportReader;
            let url = format!("wss://localhost:{port}");
            let reader = WebSocketTableReader::connect_tls(&url, ca.client_config(&[]), None)
                .await
                .unwrap();
            reader.read_all_tables().await.unwrap()
        });
        assert_tables(&tables, &[9]);
        server.join().unwrap();
    }
}

#[cfg(feature = "http")]
mod http {
    use lightstream::models::transports::http::HttpTransport;
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_https_rejects_untrusted_certificate() {
        let server_ca = TestAuthority::new();
        let client_ca = TestAuthority::new();
        let server_config = server_ca.server_config("localhost", &[b"h2"]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        let server =
            tokio::spawn(async move { HttpTransport::accept_tls(&listener, server_config).await.is_err() });

        let url = format!("https://localhost:{port}/ingest");
        let result = HttpTransport::connect_tls(&url, client_ca.client_config(&[b"h2"])).await;
        assert_rejected_certificate(result, UNKNOWN_ISSUER);
        assert!(server.await.unwrap());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_https_rejects_wrong_server_name() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[b"h2"]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        let server =
            tokio::spawn(async move { HttpTransport::accept_tls(&listener, server_config).await.is_err() });

        let url = format!("https://127.0.0.1:{port}/ingest");
        let result = HttpTransport::connect_tls(&url, ca.client_config(&[b"h2"])).await;
        assert_rejected_certificate(result, WRONG_NAME);
        assert!(server.await.unwrap());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_https_listener_rejects_plaintext_client() {
        let ca = TestAuthority::new();
        let server_config = ca.server_config("localhost", &[b"h2"]);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        let server =
            tokio::spawn(async move { HttpTransport::accept_tls(&listener, server_config).await.is_err() });

        let client = HttpTransport::connect(&format!("http://127.0.0.1:{port}/ingest")).await;
        assert!(client.is_err());
        assert!(server.await.unwrap());
    }
}
