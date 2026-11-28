//! Motif-site keys of one contig: which (position, strand, modification) rows of the pileup are
//! motif sites, and the (group, site) each belongs to. Reproduces `sites._Worker.records`.
//!
//! key  = pos << 3 | strand << 2 | modification code        (within a contig)
//! site = canonical motif << 36 | occurrence                (within a contig)
//! A key matched by motifs of several groups goes to the most specific group (fewest records), and
//! within a group to its most general motif (most records): the first of the order
//! (group size, group, -motif rank, motif).
//!
//! The strand rule (`--strand-sites`, `StrandSites`) decides when the keys of one occurrence form one
//! site; a key cut out of its occurrence gets a site of its own, (1 << 62) | key, as rec_site in Python.
use crate::error::{value, Result};
use crate::motif::{MotifDef, Scanner, Scratch};

pub const POS_BITS: u32 = 33;

pub fn mod_code(mod_type: &[u8]) -> Option<u64> {
    match mod_type {
        b"a" => Some(0),
        b"m" => Some(1),
        b"21839" => Some(2),
        b"h" => Some(3),
        _ => None,
    }
}

/// When the keys of one occurrence (both strands of a palindrome, or a motif and its reverse complement) are
/// one site; `sites._Worker.records` documents each rule.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StrandSites {
    /// always one site per occurrence
    Sum,
    /// one site per occurrence unless its keys are matched by different sets of motif groups
    Groups,
    /// one site per occurrence unless it belongs to a complement pair or its keys are matched by different
    /// numbers of groups
    Auto,
    /// every key its own site
    Split,
}

impl StrandSites {
    pub fn parse(s: &str) -> Result<StrandSites> {
        match s {
            "sum" => Ok(StrandSites::Sum),
            "groups" => Ok(StrandSites::Groups),
            "auto" => Ok(StrandSites::Auto),
            "split" => Ok(StrandSites::Split),
            _ => value(format!("strand_sites must be sum, groups, auto or split, not {s:?}")),
        }
    }

    /// Rules whose site rows carry the column `half` (a single-strand site cut out of a two-key occurrence).
    pub fn has_half(self) -> bool {
        matches!(self, StrandSites::Groups | StrandSites::Auto)
    }
}

/// Bit that marks a site id as one key's own site (rec_site in Python); occurrence ids stay below it.
const OWN_SITE: u64 = 1 << 62;

/// Keys of the current contig, ascending, with the dense site index and the group of each.
#[derive(Default)]
pub struct ContigSites {
    pub keys: Vec<u64>,
    pub site: Vec<u32>,
    pub group: Vec<i32>,
    /// site ids (canonical motif << 36 | occurrence, or OWN_SITE | key), ascending; index = dense site index
    pub site_ids: Vec<u64>,
    /// per dense site: a single-strand site cut out of an occurrence with keys on both strands (empty under
    /// rules without the column)
    pub half: Vec<bool>,
}

impl ContigSites {
    pub fn clear(&mut self) {
        self.keys.clear();
        self.site.clear();
        self.group.clear();
        self.site_ids.clear();
        self.half.clear();
    }

    /// Fills site and site_ids from one site id per key.
    pub fn index_sites(&mut self, ids: &[u64]) {
        self.site_ids.clear();
        self.site_ids.extend_from_slice(ids);
        self.site_ids.sort_unstable();
        self.site_ids.dedup();
        self.site.clear();
        self.site.reserve(ids.len());
        for id in ids {
            self.site.push(self.site_ids.partition_point(|x| x < id) as u32);
        }
    }
}

pub struct SiteBuilder {
    pub scanner: Scanner,
    scratch: Scratch,
    /// position of each motif in the order (group size, group, -rank, motif): lower wins a key
    prio: Vec<u32>,
    group_by_prio: Vec<i32>,
    modc: Vec<u64>,
    /// motif of each priority position, and whether that motif is half of a complement pair
    pair_by_prio: Vec<bool>,
    strand: StrandSites,
    tmp: Vec<(u64, u32, u64)>,
    ids: Vec<u64>,
    // per key of the contig (strand rules other than sum): the groups matching it, sorted and unique, as a
    // range of gflat, and the winner's complement-pair flag
    gflat: Vec<i32>,
    grange: Vec<(u32, u32)>,
    kpair: Vec<bool>,
    // per occurrence (dense index over the winners' site ids): number of keys and whether it is cut
    occ_ids: Vec<u64>,
    occ_n: Vec<u32>,
    occ_cut: Vec<bool>,
    occ_first: Vec<u32>,
    occ_lo: Vec<u32>,
    occ_hi: Vec<u32>,
}

impl SiteBuilder {
    pub fn new(motifs: &[MotifDef], group_of: &[i64], motif_rank: &[i64]) -> Result<SiteBuilder> {
        if group_of.len() != motifs.len() || motif_rank.len() != motifs.len() {
            return value("group_of and motif_rank must have one entry per motif");
        }
        if motifs.is_empty() {
            return value("no motifs");
        }
        for (m, &g) in motifs.iter().zip(group_of) {
            if g < 0 || g > i32::MAX as i64 {
                return value("group ids must be non-negative 32-bit integers");
            }
            if m.mod_pos < 0 || m.mod_pos >= m.seq.len() as i64 {
                return value(format!("motif {}: modified position {} is outside the motif",
                                     String::from_utf8_lossy(&m.seq), m.mod_pos));
            }
        }
        let n_groups = *group_of.iter().max().unwrap() as usize + 1;
        let mut gsize = vec![0i64; n_groups];
        for (&g, &r) in group_of.iter().zip(motif_rank) {
            gsize[g as usize] += r;
        }
        let mut order: Vec<usize> = (0..motifs.len()).collect();
        order.sort_by_key(|&i| (gsize[group_of[i] as usize], group_of[i], std::cmp::Reverse(motif_rank[i]), i));
        let mut prio = vec![0u32; motifs.len()];
        for (p, &i) in order.iter().enumerate() {
            prio[i] = p as u32;
        }
        let scanner = Scanner::new(motifs)?;
        // as sites._Worker.pair: the motif's canonical motif stands for more than one motif
        let mut n_canon = vec![0u32; motifs.len()];
        for &c in &scanner.canon {
            n_canon[c as usize] += 1;
        }
        let pair_by_prio = order.iter().map(|&i| n_canon[scanner.canon[i] as usize] > 1).collect();
        Ok(SiteBuilder {
            scanner,
            scratch: Scratch::default(),
            prio,
            group_by_prio: order.iter().map(|&i| group_of[i] as i32).collect(),
            // as sites._Worker: a motif of an unknown modification type is looked up as code 3
            modc: motifs.iter().map(|m| mod_code(m.mod_type.as_bytes()).unwrap_or(3)).collect(),
            pair_by_prio,
            strand: StrandSites::Sum,
            tmp: Vec::new(),
            ids: Vec::new(),
            gflat: Vec::new(),
            grange: Vec::new(),
            kpair: Vec::new(),
            occ_ids: Vec::new(),
            occ_n: Vec::new(),
            occ_cut: Vec::new(),
            occ_first: Vec::new(),
            occ_lo: Vec::new(),
            occ_hi: Vec::new(),
        })
    }

    pub fn with_strand_sites(mut self, strand: StrandSites) -> SiteBuilder {
        self.strand = strand;
        self
    }

    /// Deduplicated site keys of one contig.
    pub fn build(&mut self, codes: &[u8], out: &mut ContigSites) {
        out.clear();
        self.tmp.clear();
        let (sc, tmp, prio, modc) = (&self.scanner, &mut self.tmp, &self.prio, &self.modc);
        sc.scan_all(codes, &mut self.scratch, |si, start, e| {
            let (pos, strand, mi, occ) = sc.record(si, start, e);
            let mi = mi as usize;
            let key = ((pos as u64) << 3) | ((strand as u64) << 2) | modc[mi];
            tmp.push((key, prio[mi], ((sc.canon[mi] as u64) << 36) | occ as u64));
        });
        // per key: the motif that comes first in the priority order
        tmp.sort_unstable();
        self.ids.clear();
        let strand = self.strand;
        let track = matches!(strand, StrandSites::Groups | StrandSites::Auto);
        self.gflat.clear();
        self.grange.clear();
        self.kpair.clear();
        let mut i = 0;
        while i < tmp.len() {
            let (key, p, site) = tmp[i];
            let mut j = i + 1;
            while j < tmp.len() && tmp[j].0 == key {
                j += 1;
            }
            out.keys.push(key);
            out.group.push(self.group_by_prio[p as usize]);
            self.ids.push(if strand == StrandSites::Split { OWN_SITE | key } else { site });
            if track {
                // the set of groups whose motifs match this key (before the most specific one is picked)
                let a = self.gflat.len();
                self.gflat.extend(tmp[i..j].iter().map(|r| self.group_by_prio[r.1 as usize]));
                self.gflat[a..].sort_unstable();
                let mut w = a;
                for r in a..self.gflat.len() {
                    if r == a || self.gflat[r] != self.gflat[w - 1] {
                        self.gflat[w] = self.gflat[r];
                        w += 1;
                    }
                }
                self.gflat.truncate(w);
                self.grange.push((a as u32, w as u32));
                self.kpair.push(self.pair_by_prio[p as usize]);
            }
            i = j;
        }
        if track {
            self.cut_occurrences(out);
        } else {
            out.index_sites(&self.ids);
        }
    }

    /// Groups and auto: decides per occurrence (the keys whose winners share a site id) whether it is cut into
    /// one site per key, as `sites._Worker.records`: groups cuts when its keys' group sets differ; auto when the
    /// occurrence belongs to a complement pair or its keys' group counts differ. half = cut and more than one key.
    fn cut_occurrences(&mut self, out: &mut ContigSites) {
        let strand = self.strand;
        // dense occurrence index of each key
        self.occ_ids.clear();
        self.occ_ids.extend_from_slice(&self.ids);
        self.occ_ids.sort_unstable();
        self.occ_ids.dedup();
        let no = self.occ_ids.len();
        self.occ_n.clear();
        self.occ_n.resize(no, 0);
        self.occ_cut.clear();
        self.occ_cut.resize(no, false);
        self.occ_first.clear();
        self.occ_first.resize(no, u32::MAX);
        self.occ_lo.clear();
        self.occ_lo.resize(no, u32::MAX);
        self.occ_hi.clear();
        self.occ_hi.resize(no, 0);
        out.site.clear();
        out.site.reserve(self.ids.len());
        for (k, id) in self.ids.iter().enumerate() {
            let o = self.occ_ids.partition_point(|x| x < id);
            out.site.push(o as u32); // occurrence index for now
            self.occ_n[o] += 1;
            let (a, b) = self.grange[k];
            match strand {
                StrandSites::Groups => {
                    let f = self.occ_first[o];
                    if f == u32::MAX {
                        self.occ_first[o] = k as u32;
                    } else {
                        let (fa, fb) = self.grange[f as usize];
                        if self.gflat[fa as usize..fb as usize] != self.gflat[a as usize..b as usize] {
                            self.occ_cut[o] = true;
                        }
                    }
                }
                _ => {
                    let ng = b - a;
                    self.occ_lo[o] = self.occ_lo[o].min(ng);
                    self.occ_hi[o] = self.occ_hi[o].max(ng);
                    if self.kpair[k] {
                        self.occ_cut[o] = true;
                    }
                }
            }
        }
        if strand == StrandSites::Auto {
            for o in 0..no {
                if self.occ_lo[o] != self.occ_hi[o] {
                    self.occ_cut[o] = true;
                }
            }
        }
        // final site ids: the key's own site where its occurrence is cut
        for k in 0..self.ids.len() {
            if self.occ_cut[out.site[k] as usize] {
                self.ids[k] = OWN_SITE | out.keys[k];
            }
        }
        let occ_of_key = std::mem::take(&mut out.site);
        out.index_sites(&self.ids);
        out.half.clear();
        out.half.resize(out.site_ids.len(), false);
        for k in 0..self.ids.len() {
            let o = occ_of_key[k] as usize;
            if self.occ_cut[o] && self.occ_n[o] > 1 {
                out.half[out.site[k] as usize] = true;
            }
        }
    }
}
