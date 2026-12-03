//! Length-prefixed frames: `u32` BE payload length, one kind byte, the payload.

use std::io::{self, Read, Write};

use serde::{Serialize, de::DeserializeOwned};

/// Largest payload accepted; guards against a corrupt length allocating gigabytes.
pub const MAX_FRAME: u32 = 0x7fff_ffff;

/// What a frame's payload is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A UTF-8 JSON message.
    Json,
    /// Opaque bytes that follow a message announcing them (a KV blob).
    Raw,
}

/// Writes one frame.
///
/// # Errors
/// Any I/O error, or `InvalidInput` when the payload exceeds [`MAX_FRAME`].
pub fn write_frame(w: &mut impl Write, kind: Kind, payload: &[u8]) -> io::Result<()> {
    let len = u32::try_from(payload.len())
        .ok()
        .filter(|n| *n <= MAX_FRAME)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "frame too large"))?;
    w.write_all(&len.to_be_bytes())?;
    w.write_all(&[match kind {
        Kind::Json => 0,
        Kind::Raw => 1,
    }])?;
    w.write_all(payload)?;
    w.flush()
}

/// Reads one frame; `Ok(None)` is a clean EOF at a frame boundary.
///
/// # Errors
/// `UnexpectedEof` for a frame cut short, `InvalidData` for an oversize length
/// or an unknown kind byte, otherwise any I/O error.
pub fn read_frame(r: &mut impl Read) -> io::Result<Option<(Kind, Vec<u8>)>> {
    let mut head = [0u8; 5];
    let mut got = 0;
    while got < head.len() {
        match r.read(&mut head[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
    if len > MAX_FRAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "frame too large",
        ));
    }
    let kind = match head[4] {
        0 => Kind::Json,
        1 => Kind::Raw,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unknown frame kind",
            ));
        }
    };
    let mut payload = vec![0u8; len as usize];
    r.read_exact(&mut payload)?;
    Ok(Some((kind, payload)))
}

/// Writes `v` as a JSON frame.
///
/// # Errors
/// As [`write_frame`], or `InvalidData` if `v` cannot be serialized.
pub fn write_json<T: Serialize>(w: &mut impl Write, v: &T) -> io::Result<()> {
    let bytes = serde_json::to_vec(v).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    write_frame(w, Kind::Json, &bytes)
}

/// Reads one JSON frame; `Ok(None)` is a clean EOF.
///
/// # Errors
/// As [`read_frame`], plus `InvalidData` for a raw frame or malformed JSON.
pub fn read_json<T: DeserializeOwned>(r: &mut impl Read) -> io::Result<Option<T>> {
    match read_frame(r)? {
        None => Ok(None),
        Some((Kind::Json, bytes)) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)),
        Some((Kind::Raw, _)) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a JSON frame",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn a_frame_round_trips() {
        let mut buf = Vec::new();
        write_frame(&mut buf, Kind::Raw, b"abc").unwrap();
        let got = read_frame(&mut Cursor::new(buf)).unwrap().unwrap();
        assert_eq!(got, (Kind::Raw, b"abc".to_vec()));
    }

    #[test]
    fn clean_eof_is_none_but_a_cut_frame_is_an_error() {
        assert!(read_frame(&mut Cursor::new(Vec::new())).unwrap().is_none());
        let mut buf = Vec::new();
        write_frame(&mut buf, Kind::Json, b"{}").unwrap();
        buf.truncate(buf.len() - 1);
        let err = read_frame(&mut Cursor::new(buf)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn an_oversize_length_and_an_unknown_kind_are_refused() {
        let mut big = (MAX_FRAME + 1).to_be_bytes().to_vec();
        big.push(0);
        assert_eq!(
            read_frame(&mut Cursor::new(big)).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let bad = [0u8, 0, 0, 0, 9];
        assert_eq!(
            read_frame(&mut Cursor::new(bad)).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn json_helpers_round_trip() {
        let mut buf = Vec::new();
        write_json(&mut buf, &vec![1, 2, 3]).unwrap();
        let got: Vec<i32> = read_json(&mut Cursor::new(buf)).unwrap().unwrap();
        assert_eq!(got, vec![1, 2, 3]);
    }

    #[test]
    fn read_json_refuses_a_raw_frame() {
        let mut buf = Vec::new();
        write_frame(&mut buf, Kind::Raw, b"x").unwrap();
        let err = read_json::<i32>(&mut Cursor::new(buf)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn a_stream_cut_mid_header_is_an_error_not_eof() {
        let mut full = Vec::new();
        write_frame(&mut full, Kind::Json, b"{}").unwrap();
        for cut in [1, 4] {
            let err = read_frame(&mut Cursor::new(full[..cut].to_vec())).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof, "cut at {cut}");
        }
    }

    #[test]
    fn empty_frames_round_trip() {
        for kind in [Kind::Raw, Kind::Json] {
            let mut buf = Vec::new();
            write_frame(&mut buf, kind, b"").unwrap();
            let got = read_frame(&mut Cursor::new(buf)).unwrap().unwrap();
            assert_eq!(got, (kind, Vec::new()));
        }
    }

    struct InterruptOnce<R> {
        inner: R,
        fired: bool,
    }

    impl<R: Read> Read for InterruptOnce<R> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.fired {
                self.inner.read(buf)
            } else {
                self.fired = true;
                Err(io::ErrorKind::Interrupted.into())
            }
        }
    }

    #[test]
    fn an_interrupted_header_read_is_retried() {
        let mut buf = Vec::new();
        write_frame(&mut buf, Kind::Raw, b"abc").unwrap();
        let mut r = InterruptOnce {
            inner: Cursor::new(buf),
            fired: false,
        };
        let got = read_frame(&mut r).unwrap().unwrap();
        assert_eq!(got, (Kind::Raw, b"abc".to_vec()));
    }
}
