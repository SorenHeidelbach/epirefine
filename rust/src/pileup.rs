//! The pileup pass of one range: parse rows, look each row up in the motif-site keys of its contig,
//! sum counts per site and emit (contig, group, pos, n, k) when the contig ends.
//!
//! Row semantics follow `sites._parse` + `_Worker._sites`:
//!   * columns (tab or space separated): 0 contig, 1 position, 3 modification code, 5 strand,
//!     9 n_valid, 11 n_mod; lines starting with '#' are skipped;
//!   * rows with n_valid <= 0 or missing are dropped; codes other than a, m, 21839, h are dropped;
//!     strand '-' is 1, anything else 0; a missing n_mod counts as 0;
//!   * per site (motif occurrence): n = sum n_valid, k = sum n_mod over its rows; pos = lowest
//!     position among them; group = group of the site's keys;
//!   * with a strand rule that has the column (groups, auto), half = whether the site is one strand
//!     cut out of an occurrence with keys on both strands (`sites._Worker.records`).
//! Memory: the keys and accumulators of the current contig, the output rows not yet taken, and the
//! names of the contigs seen (for the contiguity check).
use crate::error::{value, Error, Result};
use crate::sites::{mod_code, ContigSites, SiteBuilder, POS_BITS};
use std::collections::{HashMap, HashSet};

const MAX_LINE: usize = 64 << 20;

/// Where the site keys of a contig come from.
pub enum Provider {
    /// motif scan + deduplication in Rust, on the encoded assembly passed with every call
    Scan { builder: Box<SiteBuilder>, offsets: Vec<i64>, lengths: Vec<i64> },
    /// keys computed by the caller (CSR over contigs; ascending within a contig)
    Keys { ptr: Vec<i64>, keys: Vec<u64>, group: Vec<i32>, site: Vec<u64> },
}

#[derive(Default)]
pub struct Out {
    pub contig: Vec<i32>,
    pub group: Vec<i32>,
    pub pos: Vec<i64>,
    pub n: Vec<i32>,
    pub k: Vec<i32>,
    /// empty unless the strand rule has the column
    pub half: Vec<i8>,
}

impl Out {
    pub fn len(&self) -> usize {
        self.contig.len()
    }

    /// Takes the first n rows; the rest stay.
    pub fn take_front(&mut self, n: usize) -> Out {
        fn front<T>(v: &mut Vec<T>, n: usize) -> Vec<T> {
            let rest = v.split_off(n.min(v.len()));
            std::mem::replace(v, rest)
        }
        Out {
            contig: front(&mut self.contig, n),
            group: front(&mut self.group, n),
            pos: front(&mut self.pos, n),
            n: front(&mut self.n, n),
            k: front(&mut self.k, n),
            half: front(&mut self.half, n),
        }
    }
}

/// Where the Python pass (`sites._run_range`) may cut a range's rows into part files: it reads the text in blocks
/// (`sites._blocks`), processes every contig of a block but its last (which may go on in the next block), and flushes
/// a part file after a block once it holds at least flush_rows rows. A reader with these checkpoints cuts its
/// batches at the same rows, so that both write the same part files.
///
/// Text offsets are relative to the start of the range. A block ends at the last line end at or before its target:
///   * grid (gzip streams, BGZF ranges, a plain file read whole): targets m * block - skip (skip: the offset of the
///     range in its first BGZF block, whose text is read and dropped), up to `stop`, then `stop`: the text before the
///     BGZF block in which the range ends (the reads stop there; the rest of the range is a block of its own);
///   * chained (a byte range of a plain file): the next target is the end of the last block + block.
/// The end of the range is a checkpoint too (before its last contig is processed).
pub struct Checkpoints {
    block: u64,
    grid: bool,
    next: u64,
    stop: Option<u64>,
    stop_done: bool,
}

impl Checkpoints {
    pub fn grid(block: u64, skip: u64) -> Checkpoints {
        let block = block.max(1);
        Checkpoints { block, grid: true, next: (skip / block + 1) * block - skip, stop: None, stop_done: false }
    }

    pub fn chained(block: u64) -> Checkpoints {
        let block = block.max(1);
        Checkpoints { block, grid: false, next: block, stop: None, stop_done: false }
    }
}

#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub lines: u64,
    pub rows_hit: u64,
    pub contigs_scanned: u64,
    pub keys: u64,
    pub scan_seconds: f64,
}

pub struct State {
    index: HashMap<Vec<u8>, u32>,
    wanted: Option<Vec<bool>>,
    provider: Provider,
    seen_known: Vec<bool>,
    seen_other: HashSet<Vec<u8>>,
    pub order: Vec<Vec<u8>>,
    carry: Vec<u8>,
    // current contig
    name: Vec<u8>,
    have_name: bool,
    active: bool,
    cid: i32,
    cs: ContigSites,
    cursor: usize,
    acc_n: Vec<i64>,
    acc_k: Vec<i64>,
    acc_pos: Vec<u64>,
    acc_group: Vec<i32>,
    /// rows carry the column half (strand rules groups and auto)
    with_half: bool,
    pub out: Out,
    pub stats: Stats,
    // checkpoints of the Python pass (None: batches cut wherever max_rows is reached at a contig end)
    cp: Option<Checkpoints>,
    /// text bytes fed so far, and the end of the last line processed
    fed: u64,
    last_end: u64,
    /// rows a batch must reach at a checkpoint, and the batch ends found (row counts into out, ascending)
    pub max_rows: usize,
    pub cuts: Vec<usize>,
}

#[inline(always)]
fn is_sep(b: u8) -> bool {
    b == b'\t' || b == b' '
}

/// Next field of `line` from *p; moves *p past the separator. Empty when the line has ended.
#[inline(always)]
fn field<'a>(line: &'a [u8], p: &mut usize) -> &'a [u8] {
    let s = (*p).min(line.len());
    let mut i = s;
    while i < line.len() && !is_sep(line[i]) {
        i += 1;
    }
    *p = i + 1;
    &line[s..i]
}

/// Integer field: None when empty (a missing value); an error when it is not an integer.
#[inline(always)]
fn int(f: &[u8], what: &str, line: &[u8]) -> Result<Option<i64>> {
    let f = match f.last() {
        Some(b'\r') => &f[..f.len() - 1],
        _ => f,
    };
    if f.is_empty() {
        return Ok(None);
    }
    let (neg, digits) = if f[0] == b'-' { (true, &f[1..]) } else { (false, f) };
    if digits.is_empty() || digits.len() > 18 {
        return Err(bad_int(what, line));
    }
    let mut v = 0i64;
    for &b in digits {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return Err(bad_int(what, line));
        }
        v = v * 10 + d as i64;
    }
    Ok(Some(if neg { -v } else { v }))
}

#[cold]
fn bad_int(what: &str, line: &[u8]) -> Error {
    let shown = String::from_utf8_lossy(&line[..line.len().min(200)]).into_owned();
    Error::Value(format!("pileup: {what} is not an integer in line: {shown}"))
}

/// Lower bound of key in ks, starting from a cursor (rows of a contig are nearly sorted).
#[inline(always)]
fn seek(ks: &[u64], mut c: usize, key: u64) -> usize {
    let len = ks.len();
    if c < len && ks[c] < key {
        let mut step = 1usize;
        let mut lo = c + 1;
        loop {
            let hi = lo + step;
            if hi >= len || ks[hi] >= key {
                let hi = hi.min(len);
                return lo + ks[lo..hi].partition_point(|&x| x < key);
            }
            lo = hi;
            step <<= 1;
        }
    }
    let mut back = 0;
    while c > 0 && ks[c - 1] >= key {
        c -= 1;
        back += 1;
        if back > 16 {
            return ks[..c].partition_point(|&x| x < key);
        }
    }
    c
}

impl State {
    pub fn new(names: &[String], wanted: Option<&[i64]>, provider: Provider, with_half: bool) -> Result<State> {
        let mut index = HashMap::with_capacity(names.len());
        for (i, n) in names.iter().enumerate() {
            index.insert(n.as_bytes().to_vec(), i as u32); // a later duplicate wins, as in Python
        }
        let wanted = match wanted {
            None => None,
            Some(w) => {
                let mut v = vec![false; names.len()];
                for &i in w {
                    if i >= 0 && (i as usize) < names.len() {
                        v[i as usize] = true;
                    }
                }
                Some(v)
            }
        };
        match &provider {
            Provider::Scan { offsets, lengths, .. } => {
                if offsets.len() != names.len() || lengths.len() != names.len() {
                    return value("offsets and lengths must have one entry per contig name");
                }
            }
            Provider::Keys { ptr, keys, group, site } => {
                if ptr.len() != names.len() + 1 || keys.len() != group.len() || keys.len() != site.len() {
                    return value("key_ptr must have len(names) + 1 entries and keys, groups, sites equal lengths");
                }
                let mut prev = 0i64;
                for &p in ptr {
                    if p < prev || p as usize > keys.len() {
                        return value("key_ptr must be non-decreasing and within the key array");
                    }
                    prev = p;
                }
                for c in 0..names.len() {
                    let ks = &keys[ptr[c] as usize..ptr[c + 1] as usize];
                    if ks.windows(2).any(|w| w[0] >= w[1]) {
                        return value(format!("keys of contig {} are not strictly ascending", names[c]));
                    }
                }
            }
        }
        Ok(State {
            index, wanted, provider, seen_known: vec![false; names.len()], seen_other: HashSet::new(), order: Vec::new(),
            carry: Vec::new(), name: Vec::new(), have_name: false, active: false, cid: -1, cs: ContigSites::default(),
            cursor: 0, acc_n: Vec::new(), acc_k: Vec::new(), acc_pos: Vec::new(), acc_group: Vec::new(),
            with_half, out: Out::default(), stats: Stats::default(), cp: None, fed: 0, last_end: 0, max_rows: 1,
            cuts: Vec::new(),
        })
    }

    /// Emits the rows of the current contig.
    fn end_contig(&mut self) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        for s in 0..self.acc_n.len() {
            let n = self.acc_n[s];
            if n == 0 {
                continue;
            }
            let k = self.acc_k[s];
            if n > i32::MAX as i64 || k > i32::MAX as i64 || k < i32::MIN as i64 {
                return Err(Error::Overflow(format!(
                    "summed counts of a site of contig {} do not fit 32 bits (n={n}, k={k})",
                    String::from_utf8_lossy(&self.name))));
            }
            self.out.contig.push(self.cid);
            self.out.group.push(self.acc_group[s]);
            self.out.pos.push(self.acc_pos[s] as i64);
            self.out.n.push(n as i32);
            self.out.k.push(k as i32);
            if self.with_half {
                self.out.half.push(self.cs.half[s] as i8);
            }
        }
        Ok(())
    }

    /// Batches end at the Python pass's checkpoints.
    pub fn set_checkpoints(&mut self, cp: Checkpoints) {
        self.cp = Some(cp);
    }

    pub fn has_checkpoints(&self) -> bool {
        self.cp.is_some()
    }

    /// The text before the BGZF block in which the range ends (known when the reader reaches it, before its text is
    /// fed).
    pub fn set_stop(&mut self, stop: u64) {
        if let Some(cp) = self.cp.as_mut() {
            if cp.stop.is_none() {
                cp.stop = Some(stop);
            }
        }
    }

    /// A block of the Python pass ends here: a batch ends if it has max_rows rows.
    fn checkpoint(&mut self) {
        let base = self.cuts.last().copied().unwrap_or(0);
        if self.out.len() >= base + self.max_rows {
            self.cuts.push(self.out.len());
        }
    }

    /// Before a line that ends at `end`: the checkpoints of every block target it passes (the block ended at the
    /// line before).
    #[inline(always)]
    fn cross(&mut self, end: u64) {
        loop {
            let cp = match self.cp.as_mut() {
                Some(cp) => cp,
                None => return,
            };
            let main = if cp.grid && cp.stop.map_or(false, |s| cp.next >= s) { None } else { Some(cp.next) };
            let stop = if cp.stop_done { None } else { cp.stop };
            let t = match (main, stop) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            let t = match t {
                Some(t) if t < end => t,
                _ => return,
            };
            if main == Some(t) {
                cp.next = if cp.grid {
                    cp.next + cp.block
                } else {
                    // a line longer than a block never ends a block (the Python pass would read it forever)
                    (self.last_end + cp.block).max(end)
                };
            }
            if stop == Some(t) {
                cp.stop_done = true;
            }
            self.checkpoint();
        }
    }

    #[cold]
    fn switch(&mut self, name: &[u8], codes: &[u8]) -> Result<()> {
        self.end_contig()?;
        if name.is_empty() {
            return value("pileup: a line starts with a separator (empty contig name)");
        }
        let id = self.index.get(name).copied();
        let fresh = match id {
            Some(i) => !std::mem::replace(&mut self.seen_known[i as usize], true),
            None => self.seen_other.insert(name.to_vec()),
        };
        if !fresh {
            return value(format!("pileup rows of contig {} are not contiguous; sort the pileup by contig",
                                 String::from_utf8_lossy(name)));
        }
        self.order.push(name.to_vec());
        self.name.clear();
        self.name.extend_from_slice(name);
        self.have_name = true;
        let i = match id {
            Some(i) if self.wanted.as_ref().map_or(true, |w| w[i as usize]) => i as usize,
            _ => return Ok(()),
        };
        match &mut self.provider {
            Provider::Scan { builder, offsets, lengths } => {
                let (o, l) = (offsets[i], lengths[i]);
                if o < 0 || l < 0 || (o + l) as usize > codes.len() {
                    return value(format!("contig {} lies outside the encoded assembly", String::from_utf8_lossy(name)));
                }
                let t = std::time::Instant::now();
                builder.build(&codes[o as usize..(o + l) as usize], &mut self.cs);
                self.stats.scan_seconds += t.elapsed().as_secs_f64();
            }
            Provider::Keys { ptr, keys, group, site } => {
                let (a, b) = (ptr[i] as usize, ptr[i + 1] as usize);
                self.cs.clear();
                self.cs.keys.extend_from_slice(&keys[a..b]);
                self.cs.group.extend_from_slice(&group[a..b]);
                self.cs.index_sites(&site[a..b]);
            }
        }
        self.stats.contigs_scanned += 1;
        self.stats.keys += self.cs.keys.len() as u64;
        if self.cs.keys.is_empty() {
            return Ok(());
        }
        let ns = self.cs.site_ids.len();
        self.acc_n.clear();
        self.acc_n.resize(ns, 0);
        self.acc_k.clear();
        self.acc_k.resize(ns, 0);
        self.acc_pos.clear();
        self.acc_pos.resize(ns, u64::MAX);
        self.acc_group.clear();
        self.acc_group.resize(ns, 0);
        self.cursor = 0;
        self.cid = i as i32;
        self.active = true;
        Ok(())
    }

    #[inline(always)]
    fn line(&mut self, line: &[u8], codes: &[u8]) -> Result<()> {
        if line.is_empty() || line[0] == b'#' || line == b"\r" {
            return Ok(());
        }
        self.stats.lines += 1;
        let nl = self.name.len();
        let mut q;
        if self.have_name && line.len() > nl && is_sep(line[nl]) && line[..nl] == self.name[..] {
            q = nl + 1;
        } else {
            q = 0;
            let name = field(line, &mut q);
            if !self.have_name || name != &self.name[..] {
                self.switch(name, codes)?;
            }
        }
        if !self.active {
            return Ok(());
        }
        let pos = match int(field(line, &mut q), "the position", line)? {
            Some(v) if v >= 0 && v < (1i64 << POS_BITS) => v as u64,
            _ => return Ok(()),
        };
        field(line, &mut q);
        let m = match mod_code(field(line, &mut q)) {
            Some(m) => m,
            None => return Ok(()),
        };
        field(line, &mut q);
        let strand: u64 = match field(line, &mut q) {
            b"" => return Ok(()),
            b"-" => 1,
            _ => 0,
        };
        let key = (pos << 3) | (strand << 2) | m;
        let c = seek(&self.cs.keys, self.cursor, key);
        self.cursor = c;
        if c >= self.cs.keys.len() || self.cs.keys[c] != key {
            return Ok(());
        }
        field(line, &mut q);
        field(line, &mut q);
        field(line, &mut q);
        let nv = match int(field(line, &mut q), "n_valid", line)? {
            Some(v) if v > 0 => v,
            _ => return Ok(()),
        };
        field(line, &mut q);
        let nm = int(field(line, &mut q), "n_mod", line)?.unwrap_or(0);
        if nv > i32::MAX as i64 || nm > i32::MAX as i64 || nm < i32::MIN as i64 {
            return Err(Error::Overflow("pileup: a count does not fit 32 bits".into()));
        }
        let s = self.cs.site[c] as usize;
        if self.acc_n[s] == 0 {
            self.acc_group[s] = self.cs.group[c];
        }
        self.acc_n[s] += nv;
        self.acc_k[s] += nm;
        if pos < self.acc_pos[s] {
            self.acc_pos[s] = pos;
        }
        self.stats.rows_hit += 1;
        Ok(())
    }

    /// buf: whole lines (the last one may lack its newline).
    /// off: text offset of buf[0] in the range.
    fn process(&mut self, buf: &[u8], off: u64, codes: &[u8]) -> Result<()> {
        let mut p = 0usize;
        let cp = self.cp.is_some();
        while p < buf.len() {
            let e = match memchr::memchr(b'\n', &buf[p..]) {
                Some(i) => p + i,
                None => buf.len(),
            };
            if cp {
                let end = off + (e + 1).min(buf.len()) as u64;
                self.cross(end);
                self.line(&buf[p..e], codes)?;
                self.last_end = end;
            } else {
                self.line(&buf[p..e], codes)?;
            }
            p = e + 1;
        }
        Ok(())
    }

    /// Next piece of the text, cut anywhere.
    pub fn feed(&mut self, data: &[u8], codes: &[u8]) -> Result<()> {
        let base = self.fed;
        self.fed += data.len() as u64;
        let cut = match memchr::memrchr(b'\n', data) {
            Some(i) => i + 1,
            None => {
                if self.carry.len() + data.len() > MAX_LINE {
                    return value("pileup: a line is longer than 64 MB; this is not a text pileup");
                }
                self.carry.extend_from_slice(data);
                return Ok(());
            }
        };
        let mut from = 0;
        if !self.carry.is_empty() {
            from = memchr::memchr(b'\n', data).unwrap() + 1;
            let mut c = std::mem::take(&mut self.carry);
            let off = base - c.len() as u64;
            c.extend_from_slice(&data[..from]);
            let r = self.process(&c, off, codes);
            c.clear();
            self.carry = c;
            r?;
        }
        self.process(&data[from..cut], base + from as u64, codes)?;
        self.carry.extend_from_slice(&data[cut..]);
        Ok(())
    }

    /// End of the range: the last line (if it has no newline) and the last contig.
    pub fn finish(&mut self, codes: &[u8]) -> Result<()> {
        if !self.carry.is_empty() {
            let c = std::mem::take(&mut self.carry);
            self.process(&c, self.fed - c.len() as u64, codes)?;
        }
        if self.cp.is_some() {
            // the last block: its contigs but the last are processed before the check
            self.checkpoint();
            self.end_contig()?;
            let base = self.cuts.last().copied().unwrap_or(0);
            if self.out.len() > base {
                self.cuts.push(self.out.len());
            }
            return Ok(());
        }
        self.end_contig()
    }
}
