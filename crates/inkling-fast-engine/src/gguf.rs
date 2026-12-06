use std::collections::HashMap;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    IQ4_NL,
    BF16,
    Other(u32),
}

impl From<u32> for GgmlType {
    fn from(v: u32) -> Self {
        match v {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            8 => GgmlType::Q8_0,
            20 => GgmlType::IQ4_NL,
            30 => GgmlType::BF16,
            x => GgmlType::Other(x),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    /// Byte offset from the start of the mmap'd file!
    pub file_offset: usize,
    pub byte_len: usize,
}

#[derive(Debug, Clone)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<MetadataValue>),
}

pub struct GgufFile {
    pub mmap_ptr: *mut u8,
    pub mmap_len: usize,
    pub file_len: usize,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
}

unsafe impl Send for GgufFile {}
unsafe impl Sync for GgufFile {}

impl Drop for GgufFile {
    fn drop(&mut self) {
        if !self.mmap_ptr.is_null() {
            unsafe {
                libc::munmap(self.mmap_ptr as *mut libc::c_void, self.mmap_len);
            }
        }
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err(format!("Unexpected EOF at {} (need {})", self.pos, n));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.read_bytes(1)?[0] as i8)
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }

    fn skip_value(&mut self, vtype: u32) -> Result<(), String> {
        match vtype {
            0 | 1 | 7 => {
                self.read_bytes(1)?;
            }
            2 | 3 => {
                self.read_bytes(2)?;
            }
            4 | 5 | 6 => {
                self.read_bytes(4)?;
            }
            10 | 11 | 12 => {
                self.read_bytes(8)?;
            }
            8 => {
                let len = self.u64()? as usize;
                self.read_bytes(len)?;
            }
            9 => {
                let etype = self.u32()?;
                let count = self.u64()? as usize;
                match etype {
                    0 | 1 | 7 => {
                        self.read_bytes(count)?;
                    }
                    2 | 3 => {
                        self.read_bytes(count * 2)?;
                    }
                    4 | 5 | 6 => {
                        self.read_bytes(count * 4)?;
                    }
                    10 | 11 | 12 => {
                        self.read_bytes(count * 8)?;
                    }
                    _ => {
                        for _ in 0..count {
                            self.skip_value(etype)?;
                        }
                    }
                }
            }
            _ => return Err(format!("Unknown GGUF metadata type {}", vtype)),
        }
        Ok(())
    }

    fn value(&mut self, vtype: u32) -> Result<MetadataValue, String> {
        Ok(match vtype {
            0 => MetadataValue::U8(self.u8()?),
            1 => MetadataValue::I8(self.i8()?),
            2 => MetadataValue::U16(self.u16()?),
            3 => MetadataValue::I16(self.i16()?),
            4 => MetadataValue::U32(self.u32()?),
            5 => MetadataValue::I32(self.i32()?),
            6 => MetadataValue::F32(self.f32()?),
            7 => MetadataValue::Bool(self.u8()? != 0),
            8 => MetadataValue::String(self.string()?),
            9 => {
                let etype = self.u32()?;
                let count = self.u64()? as usize;
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.value(etype)?);
                }
                MetadataValue::Array(v)
            }
            10 => MetadataValue::U64(self.u64()?),
            11 => MetadataValue::I64(self.i64()?),
            12 => MetadataValue::F64(self.f64()?),
            _ => return Err(format!("Unknown GGUF metadata type {}", vtype)),
        })
    }
}

fn calc_byte_len(dims: &[u64], dtype: GgmlType) -> usize {
    let nelem: usize = dims.iter().map(|&d| d as usize).product();
    match dtype {
        GgmlType::F32 => nelem * 4,
        GgmlType::F16 | GgmlType::BF16 => nelem * 2,
        GgmlType::Q4_0 | GgmlType::IQ4_NL => (nelem / 32) * 18,
        GgmlType::Q8_0 => (nelem / 32) * 34,
        GgmlType::Other(t) => panic!("Unsupported GGUF tensor type {}", t),
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        Self::open_ex(path, false)
    }

    pub fn open_weights_only<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        Self::open_ex(path, true)
    }

    fn open_ex<P: AsRef<Path>>(path: P, skip_tokenizer: bool) -> Result<Self, String> {
        let file =
            File::open(&path).map_err(|e| format!("Failed to open {:?}: {}", path.as_ref(), e))?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize };
        let mmap_len = (file_len + page_size - 1) & !(page_size - 1);

        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mmap_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!("mmap failed: {}", std::io::Error::last_os_error()));
        }

        // Hint sequential/willneed for fast page-in
        let data = unsafe { std::slice::from_raw_parts(ptr as *const u8, file_len) };
        let mut cur = Cursor { data, pos: 0 };

        let magic = cur.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err("Not a GGUF file".into());
        }
        let _version = cur.u32()?;
        let n_tensors = cur.u64()? as usize;
        let n_kv = cur.u64()? as usize;

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let k = cur.string()?;
            let vt = cur.u32()?;
            if skip_tokenizer && k.starts_with("tokenizer.") {
                cur.skip_value(vt)?;
            } else {
                let v = cur.value(vt)?;
                metadata.insert(k, v);
            }
        }

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.string()?;
            let ndims = cur.u32()? as usize;
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(cur.u64()?);
            }
            let dtype = GgmlType::from(cur.u32()?);
            let rel_offset = cur.u64()? as usize;
            let byte_len = calc_byte_len(&dims, dtype);
            raw_tensors.push((name, dims, dtype, rel_offset, byte_len));
        }

        let alignment = match metadata.get("general.alignment") {
            Some(MetadataValue::U32(a)) => *a as usize,
            _ => 32,
        };
        let data_start = (cur.pos + alignment - 1) & !(alignment - 1);

        let mut tensors = HashMap::with_capacity(n_tensors);
        for (name, dims, dtype, rel_offset, byte_len) in raw_tensors {
            let file_offset = data_start + rel_offset;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    dtype,
                    file_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap_ptr: ptr as *mut u8,
            mmap_len,
            file_len,
            metadata,
            tensors,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor: {}", name))
    }

    pub fn slice(&self, t: &TensorInfo) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.mmap_ptr.add(t.file_offset), t.byte_len) }
    }
}
