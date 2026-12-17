// Copyright Peter G. Bower 2025-2026.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! # Base64 decoder
//!
//! Standard base64 decoding with optional `=` padding, as RFC 4648 defines
//! it.
//!
//! The Parquet reader uses it for the footer's `ARROW:schema` entry, which
//! stores the Arrow IPC schema message as base64 text. The matching encoder
//! is `encoders::base64`.

use crate::error::IoError;

/// Decodes standard base64 text with optional `=` padding.
///
/// Returns `IoError::Format` for text outside the base64 alphabet.
pub(crate) fn decode_base64(text: &str) -> Result<Vec<u8>, IoError> {
    let symbols = text.trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(symbols.len() * 3 / 4);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for &symbol in symbols {
        let value = match symbol {
            b'A'..=b'Z' => symbol - b'A',
            b'a'..=b'z' => symbol - b'a' + 26,
            b'0'..=b'9' => symbol - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => {
                return Err(IoError::Format(format!(
                    "invalid base64 symbol {:?}",
                    symbol as char
                )));
            }
        };
        acc = (acc << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_base64_matches_rfc_4648_vectors() {
        assert_eq!(decode_base64("").unwrap(), b"");
        assert_eq!(decode_base64("Zg==").unwrap(), b"f");
        assert_eq!(decode_base64("Zm8=").unwrap(), b"fo");
        assert_eq!(decode_base64("Zm9v").unwrap(), b"foo");
        assert_eq!(decode_base64("Zm9vYg==").unwrap(), b"foob");
        assert_eq!(decode_base64("Zm9vYmE=").unwrap(), b"fooba");
        assert_eq!(decode_base64("Zm9vYmFy").unwrap(), b"foobar");
    }

    #[test]
    fn decode_base64_rejects_symbols_outside_the_alphabet() {
        assert!(matches!(decode_base64("Zm9v!"), Err(IoError::Format(_))));
    }
}
