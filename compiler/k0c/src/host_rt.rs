use std::collections::HashMap;
#[cfg(not(windows))]
use std::io::{Read, Write};
#[cfg(not(windows))]
use std::net::TcpStream;
#[cfg(not(windows))]
use std::time::Duration;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::ast::Event;
use crate::vm::ARENA_MASK;

pub const STATUS_OK: u64 = 0;
pub const STATUS_ERR_IO: u64 = 1;
pub const STATUS_ERR_NET: u64 = 2;
pub const STATUS_ERR_PERMISSION_DENIED: u64 = 3;

#[derive(Clone, Copy, Default, Debug)]
pub struct HostCapabilities {
    pub allow_fs: bool,
    pub allow_net: bool,
    pub allow_clip: bool,
    pub allow_audio: bool,
}

#[cfg(windows)]
#[link(name = "user32")]
extern "system" {
    fn OpenClipboard(hwnd_new_owner: usize) -> i32;
    fn CloseClipboard() -> i32;
    fn EmptyClipboard() -> i32;
    fn GetClipboardData(u_format: u32) -> usize;
    fn SetClipboardData(u_format: u32, h_mem: usize) -> usize;
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GlobalAlloc(u_flags: u32, dw_bytes: usize) -> usize;
    fn GlobalLock(h_mem: usize) -> *mut u8;
    fn GlobalUnlock(h_mem: usize) -> i32;
}

#[cfg(windows)]
#[link(name = "winmm")]
extern "system" {
    fn PlaySoundA(psz_sound: *const u8, hmod: usize, fdw_sound: u32) -> i32;
}

#[cfg(windows)]
#[repr(C)]
struct UrlComponentsW {
    dw_struct_size: u32,
    lpsz_scheme: *mut u16,
    dw_scheme_length: u32,
    n_scheme: i32,
    lpsz_host_name: *mut u16,
    dw_host_name_length: u32,
    n_port: u16,
    lpsz_user_name: *mut u16,
    dw_user_name_length: u32,
    lpsz_password: *mut u16,
    dw_password_length: u32,
    lpsz_url_path: *mut u16,
    dw_url_path_length: u32,
    lpsz_extra_info: *mut u16,
    dw_extra_info_length: u32,
}

#[cfg(windows)]
#[link(name = "winhttp")]
extern "system" {
    fn WinHttpOpen(
        psz_agent_w: *const u16,
        dw_access_type: u32,
        psz_proxy_w: *const u16,
        psz_proxy_bypass_w: *const u16,
        dw_flags: u32,
    ) -> isize;
    fn WinHttpCrackUrl(
        pwsz_url: *const u16,
        dw_url_length: u32,
        dw_flags: u32,
        lp_url_components: *mut UrlComponentsW,
    ) -> i32;
    fn WinHttpConnect(
        h_session: isize,
        pswz_server_name: *const u16,
        n_server_port: u16,
        dw_reserved: u32,
    ) -> isize;
    fn WinHttpOpenRequest(
        h_connect: isize,
        pwsz_verb: *const u16,
        pwsz_object_name: *const u16,
        pwsz_version: *const u16,
        pwsz_referrer: *const u16,
        ppwsz_accept_types: *const *const u16,
        dw_flags: u32,
    ) -> isize;
    fn WinHttpSendRequest(
        h_request: isize,
        lpsz_headers: *const u16,
        dw_headers_length: u32,
        lp_optional: *const u8,
        dw_optional_length: u32,
        dw_total_length: u32,
        dw_context: usize,
    ) -> i32;
    fn WinHttpReceiveResponse(h_request: isize, lp_reserved: *mut u8) -> i32;
    fn WinHttpQueryHeaders(
        h_request: isize,
        dw_info_level: u32,
        pwsz_name: *const u16,
        lp_buffer: *mut u8,
        lpdw_buffer_length: *mut u32,
        lpdw_index: *mut u32,
    ) -> i32;
    fn WinHttpReadData(
        h_request: isize,
        lp_buffer: *mut u8,
        dw_number_of_bytes_to_read: u32,
        lpdw_number_of_bytes_read: *mut u32,
    ) -> i32;
    fn WinHttpSetTimeouts(
        h_internet: isize,
        n_resolve_timeout: i32,
        n_connect_timeout: i32,
        n_send_timeout: i32,
        n_receive_timeout: i32,
    ) -> i32;
    fn WinHttpCloseHandle(h_internet: isize) -> i32;
}

pub struct NativeHostRt {
    pub start: Instant,
    pub kv: HashMap<u64, u64>,
    pub metrics: Vec<u64>,
    pub events: Vec<Event>,
    pub ch0_val: u64,
    pub last_rpc_resp: u64,
    pub caps: HostCapabilities,
    pub arena_ptr: *mut u64,
    pub mem_ptr: *mut u64,
    pub last_audio_wav: Vec<u8>,
}

impl NativeHostRt {
    pub fn new(ch0_val: u64) -> Self {
        Self::new_with_caps(ch0_val, HostCapabilities::default())
    }

    pub fn new_with_caps(ch0_val: u64, caps: HostCapabilities) -> Self {
        Self {
            start: Instant::now(),
            kv: HashMap::new(),
            metrics: Vec::new(),
            events: Vec::new(),
            ch0_val,
            last_rpc_resp: 0,
            caps,
            arena_ptr: std::ptr::null_mut(),
            mem_ptr: std::ptr::null_mut(),
            last_audio_wav: Vec::new(),
        }
    }

    #[inline]
    pub fn encode_resp(status: u64, result: u64, meta: u64) -> u64 {
        ((status & 0xFF) << 56) | ((meta & 0xFFFF) << 40) | (result & 0xFF_FFFF_FFFF)
    }

    fn read_arena_bytes(&self, word_idx: usize, max_len: usize) -> Vec<u8> {
        if self.arena_ptr.is_null() || max_len == 0 {
            return Vec::new();
        }
        let cap = max_len.min(65536);
        let mut out = Vec::with_capacity(cap);
        for i in 0..cap {
            let w = unsafe { *self.arena_ptr.add((word_idx + (i >> 3)) & ARENA_MASK) };
            let b = ((w >> ((i & 7) * 8)) & 0xFF) as u8;
            out.push(b);
        }
        out
    }

    fn read_arena_cstr(&self, word_idx: usize) -> String {
        if self.arena_ptr.is_null() {
            return String::new();
        }
        let mut bytes = Vec::new();
        for i in 0..4096usize {
            let w = unsafe { *self.arena_ptr.add((word_idx + (i >> 3)) & ARENA_MASK) };
            let b = ((w >> ((i & 7) * 8)) & 0xFF) as u8;
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn write_arena_bytes(&mut self, word_idx: usize, data: &[u8]) -> usize {
        if self.arena_ptr.is_null() {
            return 0;
        }
        let words = (data.len() + 7) / 8;
        for w_off in 0..words {
            let mut val = 0u64;
            for b_off in 0..8 {
                let idx = w_off * 8 + b_off;
                if idx < data.len() {
                    val |= (data[idx] as u64) << (b_off * 8);
                }
            }
            unsafe {
                *self.arena_ptr.add((word_idx + w_off) & ARENA_MASK) = val;
            }
        }
        if data.len() % 8 == 0 {
            unsafe {
                *self.arena_ptr.add((word_idx + words) & ARENA_MASK) = 0;
            }
        }
        data.len()
    }

    #[cfg(windows)]
    fn http_request_sync(
        method: &str,
        url: &str,
        body_opt: Option<&[u8]>,
        max_len: usize,
    ) -> Result<(u16, Vec<u8>), ()> {
        const WINHTTP_ACCESS_TYPE_DEFAULT_PROXY: u32 = 0;
        const INTERNET_SCHEME_HTTPS: i32 = 2;
        const WINHTTP_FLAG_SECURE: u32 = 0x0080_0000;
        const WINHTTP_QUERY_STATUS_CODE: u32 = 19;
        const WINHTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;

        let to_wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
        let url_w: Vec<u16> = url.encode_utf16().collect();
        if url_w.is_empty() {
            return Err(());
        }

        let mut host_buf = vec![0u16; 256];
        let mut path_buf = vec![0u16; 2048];
        let mut extra_buf = vec![0u16; 1024];
        let mut uc = UrlComponentsW {
            dw_struct_size: std::mem::size_of::<UrlComponentsW>() as u32,
            lpsz_scheme: std::ptr::null_mut(),
            dw_scheme_length: 0,
            n_scheme: 0,
            lpsz_host_name: host_buf.as_mut_ptr(),
            dw_host_name_length: host_buf.len() as u32,
            n_port: 0,
            lpsz_user_name: std::ptr::null_mut(),
            dw_user_name_length: 0,
            lpsz_password: std::ptr::null_mut(),
            dw_password_length: 0,
            lpsz_url_path: path_buf.as_mut_ptr(),
            dw_url_path_length: path_buf.len() as u32,
            lpsz_extra_info: extra_buf.as_mut_ptr(),
            dw_extra_info_length: extra_buf.len() as u32,
        };

        unsafe {
            if WinHttpCrackUrl(url_w.as_ptr(), url_w.len() as u32, 0, &mut uc) == 0 {
                return Err(());
            }
            let host_len = uc.dw_host_name_length as usize;
            if host_len == 0 || host_len >= host_buf.len() {
                return Err(());
            }
            host_buf[host_len] = 0;

            let mut full_path = Vec::with_capacity(
                uc.dw_url_path_length as usize + uc.dw_extra_info_length as usize + 2,
            );
            if uc.dw_url_path_length > 0 {
                full_path.extend_from_slice(&path_buf[..uc.dw_url_path_length as usize]);
            } else {
                full_path.push(b'/' as u16);
            }
            if uc.dw_extra_info_length > 0 {
                full_path.extend_from_slice(&extra_buf[..uc.dw_extra_info_length as usize]);
            }
            full_path.push(0);

            let agent_w = to_wide("AgentZero/2.3");
            let session = WinHttpOpen(
                agent_w.as_ptr(),
                WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                std::ptr::null(),
                std::ptr::null(),
                0,
            );
            if session == 0 {
                return Err(());
            }
            WinHttpSetTimeouts(session, 5000, 5000, 5000, 5000);

            let conn = WinHttpConnect(session, host_buf.as_ptr(), uc.n_port, 0);
            if conn == 0 {
                WinHttpCloseHandle(session);
                return Err(());
            }

            let verb_w = to_wide(method);
            let flags = if uc.n_scheme == INTERNET_SCHEME_HTTPS {
                WINHTTP_FLAG_SECURE
            } else {
                0
            };
            let req = WinHttpOpenRequest(
                conn,
                verb_w.as_ptr(),
                full_path.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                flags,
            );
            if req == 0 {
                WinHttpCloseHandle(conn);
                WinHttpCloseHandle(session);
                return Err(());
            }

            let hdr_w = to_wide("Content-Type: application/json\r\n");
            let (hdr_ptr, hdr_len, opt_ptr, opt_len) = match body_opt {
                Some(b) => (hdr_w.as_ptr(), (hdr_w.len() - 1) as u32, b.as_ptr(), b.len() as u32),
                None => (std::ptr::null(), 0, std::ptr::null(), 0),
            };

            let ok_send = WinHttpSendRequest(req, hdr_ptr, hdr_len, opt_ptr, opt_len, opt_len, 0);
            if ok_send == 0 || WinHttpReceiveResponse(req, std::ptr::null_mut()) == 0 {
                WinHttpCloseHandle(req);
                WinHttpCloseHandle(conn);
                WinHttpCloseHandle(session);
                return Err(());
            }

            let mut status_code: u32 = 200;
            let mut status_sz: u32 = std::mem::size_of::<u32>() as u32;
            let mut idx: u32 = 0;
            let _ = WinHttpQueryHeaders(
                req,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                std::ptr::null(),
                (&mut status_code as *mut u32) as *mut u8,
                &mut status_sz,
                &mut idx,
            );

            let cap = max_len.max(1).min(65536);
            let mut out = Vec::new();
            let mut chunk = [0u8; 2048];
            while out.len() < cap {
                let want = (cap - out.len()).min(chunk.len()) as u32;
                let mut read: u32 = 0;
                if WinHttpReadData(req, chunk.as_mut_ptr(), want, &mut read) == 0 || read == 0 {
                    break;
                }
                out.extend_from_slice(&chunk[..read as usize]);
            }

            WinHttpCloseHandle(req);
            WinHttpCloseHandle(conn);
            WinHttpCloseHandle(session);
            Ok((status_code as u16, out))
        }
    }

    #[cfg(not(windows))]
    fn http_request_sync(
        method: &str,
        url: &str,
        body_opt: Option<&[u8]>,
        max_len: usize,
    ) -> Result<(u16, Vec<u8>), ()> {
        let rest = url.strip_prefix("http://").ok_or(())?;
        let (host_port, path) = match rest.find('/') {
            Some(pos) => (&rest[..pos], &rest[pos..]),
            None => (rest, "/"),
        };
        let addr = if host_port.contains(':') {
            host_port.to_string()
        } else {
            format!("{host_port}:80")
        };
        let mut stream = TcpStream::connect(&addr).map_err(|_| ())?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        let body = body_opt.unwrap_or(&[]);
        let hdr = if body_opt.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nUser-Agent: AgentZero/2.3\r\n\r\n",
                body.len()
            )
        } else {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\nUser-Agent: AgentZero/2.3\r\n\r\n"
            )
        };
        stream.write_all(hdr.as_bytes()).map_err(|_| ())?;
        if !body.is_empty() {
            stream.write_all(body).map_err(|_| ())?;
        }
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).map_err(|_| ())?;

        let hdr_end = raw.windows(4).position(|w| w == b"\r\n\r\n");
        let (status_code, resp_body) = match hdr_end {
            Some(pos) => {
                let hdr_str = String::from_utf8_lossy(&raw[..pos]);
                let code = hdr_str
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|c| c.parse::<u16>().ok())
                    .unwrap_or(200);
                let b = &raw[pos + 4..];
                (code, b[..b.len().min(max_len)].to_vec())
            }
            None => (200, raw[..raw.len().min(max_len)].to_vec()),
        };
        Ok((status_code, resp_body))
    }

    #[cfg(windows)]
    fn clip_get_bytes(max_len: usize) -> Option<Vec<u8>> {
        unsafe {
            if OpenClipboard(0) == 0 {
                return None;
            }
            let h = GetClipboardData(1); // CF_TEXT
            let mut out = Vec::new();
            if h != 0 {
                let ptr = GlobalLock(h);
                if !ptr.is_null() {
                    for i in 0..max_len.min(65536) {
                        let b = *ptr.add(i);
                        if b == 0 {
                            break;
                        }
                        out.push(b);
                    }
                    GlobalUnlock(h);
                }
            }
            CloseClipboard();
            Some(out)
        }
    }

    #[cfg(windows)]
    fn clip_set_bytes(data: &[u8]) -> bool {
        unsafe {
            let h = GlobalAlloc(2, data.len() + 1); // GMEM_MOVEABLE
            if h == 0 {
                return false;
            }
            let ptr = GlobalLock(h);
            if ptr.is_null() {
                return false;
            }
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
            *ptr.add(data.len()) = 0;
            GlobalUnlock(h);
            if OpenClipboard(0) == 0 {
                return false;
            }
            EmptyClipboard();
            let ok = SetClipboardData(1, h) != 0;
            CloseClipboard();
            ok
        }
    }

    pub fn handle_rpc(&mut self, req: u64) -> u64 {
        let tool_id = (req >> 48) & 0xFFFF;
        let op = (req >> 40) & 0xFF;
        let arg = req & 0xFF_FFFF_FFFF;
        match tool_id {
            0 => Self::encode_resp(STATUS_OK, 1, 0), // Ping
            1 => {
                let us = (self.start.elapsed().as_micros() as u64) & 0xFF_FFFF_FFFF;
                Self::encode_resp(STATUS_OK, us, 0)
            }
            2 => match op {
                0 => {
                    let v = self.kv.get(&arg).copied().unwrap_or(0);
                    Self::encode_resp(STATUS_OK, v, 0)
                }
                1 => {
                    let key = (arg >> 24) & 0xFFFF;
                    let val = arg & 0xFFFFFF;
                    self.kv.insert(key, val);
                    Self::encode_resp(STATUS_OK, val, 0)
                }
                _ => Self::encode_resp(STATUS_ERR_IO, 0, 0),
            },
            3 => {
                self.metrics.push(arg);
                Self::encode_resp(STATUS_OK, arg, 0)
            }
            4 => {
                let score = (arg.wrapping_mul(37).wrapping_add(13)) & 0xFFFF;
                Self::encode_resp(STATUS_OK, score, 0)
            }
            10 => {
                // File Write (path_idx:16 | buf_idx:16 | len:16)
                if !self.caps.allow_fs {
                    return Self::encode_resp(STATUS_ERR_PERMISSION_DENIED, 0, 0);
                }
                let path_idx = (req & 0xFFFF) as usize;
                let buf_idx = ((req >> 16) & 0xFFFF) as usize;
                let len = ((req >> 32) & 0xFFFF) as usize;
                let path = self.read_arena_cstr(path_idx);
                let data = self.read_arena_bytes(buf_idx, len);
                match std::fs::write(&path, &data) {
                    Ok(()) => Self::encode_resp(STATUS_OK, data.len() as u64, 0),
                    Err(_) => Self::encode_resp(STATUS_ERR_IO, 0, 0),
                }
            }
            20 => {
                // File Append (path_idx:16 | buf_idx:16 | len:16)
                if !self.caps.allow_fs {
                    return Self::encode_resp(STATUS_ERR_PERMISSION_DENIED, 0, 0);
                }
                let path_idx = (req & 0xFFFF) as usize;
                let buf_idx = ((req >> 16) & 0xFFFF) as usize;
                let len = ((req >> 32) & 0xFFFF) as usize;
                let path = self.read_arena_cstr(path_idx);
                let data = self.read_arena_bytes(buf_idx, len);
                let res = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .and_then(|mut f| std::io::Write::write_all(&mut f, &data));
                match res {
                    Ok(()) => Self::encode_resp(STATUS_OK, data.len() as u64, 0),
                    Err(_) => Self::encode_resp(STATUS_ERR_IO, 0, 0),
                }
            }
            11 => {
                // File Read (path_idx:16 | buf_idx:16 | max_len:16)
                if !self.caps.allow_fs {
                    return Self::encode_resp(STATUS_ERR_PERMISSION_DENIED, 0, 0);
                }
                let path_idx = (req & 0xFFFF) as usize;
                let buf_idx = ((req >> 16) & 0xFFFF) as usize;
                let raw_max = ((req >> 32) & 0xFFFF) as usize;
                let max_len = if raw_max == 0 { 262_144 } else { raw_max };
                let path = self.read_arena_cstr(path_idx);
                match std::fs::read(&path) {
                    Ok(data) => {
                        let n = self.write_arena_bytes(buf_idx, &data[..data.len().min(max_len)]);
                        Self::encode_resp(STATUS_OK, n as u64, 0)
                    }
                    Err(_) => Self::encode_resp(STATUS_ERR_IO, 0, 0),
                }
            }
            12 => {
                // HTTP/HTTPS GET (url_idx:16 | buf_idx:16 | max_len:16)
                if !self.caps.allow_net {
                    return Self::encode_resp(STATUS_ERR_PERMISSION_DENIED, 0, 0);
                }
                let url_idx = (req & 0xFFFF) as usize;
                let buf_idx = ((req >> 16) & 0xFFFF) as usize;
                let max_len = ((req >> 32) & 0xFFFF) as usize;
                let url = self.read_arena_cstr(url_idx);
                match Self::http_request_sync("GET", &url, None, max_len) {
                    Ok((code, body)) => {
                        if !self.mem_ptr.is_null() {
                            unsafe {
                                *self.mem_ptr.add(251) = code as u64;
                                *self.mem_ptr.add(252) = code as u64;
                            }
                        }
                        let n = self.write_arena_bytes(buf_idx, &body);
                        Self::encode_resp(STATUS_OK, n as u64, code as u64)
                    }
                    Err(()) => Self::encode_resp(STATUS_ERR_NET, 0, 0),
                }
            }
            16 => {
                // HTTP/HTTPS POST (url_idx:16 | req_buf_idx:16 | resp_buf_idx:16)
                if !self.caps.allow_net {
                    return Self::encode_resp(STATUS_ERR_PERMISSION_DENIED, 0, 0);
                }
                let url_idx = (req & 0xFFFF) as usize;
                let req_buf_idx = ((req >> 16) & 0xFFFF) as usize;
                let resp_buf_idx = ((req >> 32) & 0xFFFF) as usize;
                let url = self.read_arena_cstr(url_idx);
                let (req_len, max_resp_len) = if !self.mem_ptr.is_null() {
                    unsafe {
                        let rl = *self.mem_ptr.add(250) as usize;
                        let mr = *self.mem_ptr.add(251) as usize;
                        (rl, if mr == 0 { 4096 } else { mr })
                    }
                } else {
                    (0, 4096)
                };
                let req_body = if req_len == 0 {
                    self.read_arena_cstr(req_buf_idx).into_bytes()
                } else {
                    self.read_arena_bytes(req_buf_idx, req_len)
                };
                match Self::http_request_sync("POST", &url, Some(&req_body), max_resp_len) {
                    Ok((code, body)) => {
                        if !self.mem_ptr.is_null() {
                            unsafe {
                                *self.mem_ptr.add(252) = code as u64;
                            }
                        }
                        let n = self.write_arena_bytes(resp_buf_idx, &body);
                        Self::encode_resp(STATUS_OK, n as u64, code as u64)
                    }
                    Err(()) => Self::encode_resp(STATUS_ERR_NET, 0, 0),
                }
            }
            13 => {
                // Clipboard Get (buf_idx:16 | max_len:16)
                if !self.caps.allow_clip {
                    return Self::encode_resp(STATUS_ERR_PERMISSION_DENIED, 0, 0);
                }
                let buf_idx = (req & 0xFFFF) as usize;
                let max_len = ((req >> 16) & 0xFFFF) as usize;
                #[cfg(windows)]
                {
                    match Self::clip_get_bytes(max_len) {
                        Some(data) => {
                            let n = self.write_arena_bytes(buf_idx, &data);
                            Self::encode_resp(STATUS_OK, n as u64, 0)
                        }
                        None => Self::encode_resp(STATUS_ERR_IO, 0, 0),
                    }
                }
                #[cfg(not(windows))]
                {
                    let _ = (buf_idx, max_len);
                    Self::encode_resp(STATUS_ERR_IO, 0, 0)
                }
            }
            14 => {
                // Clipboard Set (buf_idx:16 | len:16)
                if !self.caps.allow_clip {
                    return Self::encode_resp(STATUS_ERR_PERMISSION_DENIED, 0, 0);
                }
                let buf_idx = (req & 0xFFFF) as usize;
                let len = ((req >> 16) & 0xFFFF) as usize;
                let data = self.read_arena_bytes(buf_idx, len);
                #[cfg(windows)]
                {
                    if Self::clip_set_bytes(&data) {
                        Self::encode_resp(STATUS_OK, data.len() as u64, 0)
                    } else {
                        Self::encode_resp(STATUS_ERR_IO, 0, 0)
                    }
                }
                #[cfg(not(windows))]
                {
                    let _ = data;
                    Self::encode_resp(STATUS_ERR_IO, 0, 0)
                }
            }
            15 => {
                // Unix epoch ms (always allowed)
                let ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0)
                    & 0xFF_FFFF_FFFF;
                Self::encode_resp(STATUS_OK, ms, 0)
            }
            17 => {
                // Native Audio Play (buf_idx:16 | n_samples:16)
                if !self.caps.allow_audio {
                    return Self::encode_resp(STATUS_ERR_PERMISSION_DENIED, 0, 0);
                }
                let buf_idx = (req & 0xFFFF) as usize;
                let n_samples = (((req >> 16) & 0xFFFF) as usize).min(44100);
                let data_bytes = (n_samples * 2) as u32;
                let riff_size = 36u32 + data_bytes;
                let mut wav = Vec::with_capacity(44 + data_bytes as usize);
                wav.extend_from_slice(b"RIFF");
                wav.extend_from_slice(&riff_size.to_le_bytes());
                wav.extend_from_slice(b"WAVEfmt ");
                wav.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
                wav.extend_from_slice(&1u16.to_le_bytes());  // PCM format
                wav.extend_from_slice(&1u16.to_le_bytes());  // 1 channel (mono)
                wav.extend_from_slice(&22050u32.to_le_bytes()); // 22050 Hz
                wav.extend_from_slice(&(22050u32 * 2).to_le_bytes()); // byte rate
                wav.extend_from_slice(&2u16.to_le_bytes());  // block align
                wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
                wav.extend_from_slice(b"data");
                wav.extend_from_slice(&data_bytes.to_le_bytes());
                if !self.arena_ptr.is_null() {
                    for i in 0..n_samples {
                        let s_u16 = unsafe { (*self.arena_ptr.add((buf_idx + i) & ARENA_MASK)) as u16 };
                        let s_i16 = (s_u16 as i32 - 32768).clamp(-32768, 32767) as i16;
                        wav.extend_from_slice(&s_i16.to_le_bytes());
                    }
                } else {
                    wav.resize(44 + data_bytes as usize, 0);
                }
                self.last_audio_wav = wav;
                #[cfg(windows)]
                {
                    const SND_SYNC: u32 = 0x0000;
                    const SND_ASYNC: u32 = 0x0001;
                    const SND_MEMORY: u32 = 0x0004;
                    let _ = SND_SYNC;
                    let ok = unsafe { PlaySoundA(self.last_audio_wav.as_ptr(), 0, SND_MEMORY | SND_ASYNC) };
                    if ok != 0 {
                        Self::encode_resp(STATUS_OK, n_samples as u64, 0)
                    } else {
                        Self::encode_resp(STATUS_ERR_IO, 0, 0)
                    }
                }
                #[cfg(not(windows))]
                {
                    Self::encode_resp(STATUS_OK, n_samples as u64, 0)
                }
            }
            18 => {
                // CLI Args Read (buf_idx:16 | max_len:16)
                let buf_idx = (req & 0xFFFF) as usize;
                let max_len = ((req >> 16) & 0xFFFF) as usize;
                let joined = std::env::args().collect::<Vec<_>>().join(" ");
                let bytes = joined.as_bytes();
                let n = self.write_arena_bytes(buf_idx, &bytes[..bytes.len().min(max_len)]);
                Self::encode_resp(STATUS_OK, n as u64, 0)
            }
            19 => {
                // Stdout Write (buf_idx:16 | len:16)
                let buf_idx = (req & 0xFFFF) as usize;
                let len = ((req >> 16) & 0xFFFF) as usize;
                let data = self.read_arena_bytes(buf_idx, len);
                let mut out = std::io::stdout();
                match std::io::Write::write_all(&mut out, &data) {
                    Ok(()) => {
                        let _ = std::io::Write::flush(&mut out);
                        Self::encode_resp(STATUS_OK, data.len() as u64, 0)
                    }
                    Err(_) => Self::encode_resp(STATUS_ERR_IO, 0, 0),
                }
            }
            _ => Self::encode_resp(255, 0, 0),
        }
    }
}

macro_rules! jit_callback {
    ($vis:vis fn $name:ident($($arg:ident: $arg_ty:ty),*) -> $ret:ty $body:block) => {
        #[cfg(target_arch = "x86_64")]
        $vis extern "win64" fn $name($($arg: $arg_ty),*) -> $ret $body
        #[cfg(not(target_arch = "x86_64"))]
        $vis extern "C" fn $name($($arg: $arg_ty),*) -> $ret $body
    };
}

jit_callback!(pub fn native_emit(ctx: *mut u64, ch: u64, payload: u64) -> u64 {
    unsafe {
        let rt = &mut *(ctx as *mut NativeHostRt);
        rt.events.push(Event::Emit {
            channel: ch,
            payload,
        });
        if ch == 10 {
            rt.last_rpc_resp = rt.handle_rpc(payload);
        }
    }
    payload
});

jit_callback!(pub fn native_recv(ctx: *mut u64, ch: u64) -> u64 {
    unsafe {
        let rt = &mut *(ctx as *mut NativeHostRt);
        let val = if ch == 11 {
            rt.last_rpc_resp
        } else {
            rt.ch0_val
        };
        rt.events.push(Event::Recv { channel: ch, val });
        val
    }
});


#[cfg(test)]
mod v35_io_tests {
    use super::*;

    #[test]
    fn rpc_cli_args_and_stdout_work() {
        let mut arena = vec![0u64; 1024];
        let mut rt = NativeHostRt::new(0);
        rt.arena_ptr = arena.as_mut_ptr();
        // svc 18: read CLI args into arena word 4 (max 64 bytes)
        let req_args = (18u64 << 48) | (64u64 << 16) | 4u64;
        let resp_args = rt.handle_rpc(req_args);
        assert_eq!(resp_args >> 56, STATUS_OK);
        let n_args = resp_args & 0xFF_FFFF_FFFF;
        assert!(n_args > 0, "expected non-empty process argv");

        // svc 19: write 0 bytes to stdout (clean no-op check)
        let req_out = (19u64 << 48) | (0u64 << 16) | 4u64;
        let resp_out = rt.handle_rpc(req_out);
        assert_eq!(resp_out >> 56, STATUS_OK);
        assert_eq!(resp_out & 0xFF_FFFF_FFFF, 0);
    }
}
