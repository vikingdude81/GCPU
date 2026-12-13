// sbx_agent.h - one agent turn, end to end, on the GPU (host- and device-compilable).
//
//   model turn (token ids) -> tool calls (parsed from the ids: the <tool_call> / </tool_call> special tokens
//   bound them, so text can never forge one) -> capability policy -> GPU tool execution (workspace, shell)
//   or an escalation record for the host jail -> tool results -> RESUME tokens (chat-template framing, results
//   BPE-encoded with allow_special = false: a tool output cannot become a control token).
//
// Qwen4 tool-call format (chat template): <tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n
// </function>\n</tool_call>; a tool result renders as <|im_start|>tool\nCONTENT\n<|im_end|>\n.
#pragma once
#include "sbx_sh_exec.h"
#include "sbx_ps.h"
#include "sbx_tok.h"

// LOCAL PATCH (GCPU_QWEN3): Qwen3-family control-token ids (vocab 151k) instead of Qwen4's.
#ifdef GCPU_QWEN3
enum { Q4_ENDOFTEXT = 151643, Q4_IM_START = 151644, Q4_IM_END = 151645,
       Q4_TC_START = 151657, Q4_TC_END = 151658, Q4_THINK = 151667, Q4_THINK_END = 151668 };
#else
enum { Q4_ENDOFTEXT = 248044, Q4_IM_START = 248045, Q4_IM_END = 248046, Q4_TC_START = 248058, Q4_TC_END = 248059,
       Q4_THINK = 248068, Q4_THINK_END = 248069 };
#endif

enum { TOOL_BASH, TOOL_READ, TOOL_WRITE, TOOL_EDIT, TOOL_GLOB, TOOL_GREP, TOOL_LIST, TOOL_TODO, TOOL_WEBFETCH,
       TOOL_SKILL, TOOL_TASK, TOOL_PWSH, TOOL_UNKNOWN };
enum { PL_GPU, PL_JAIL, PL_NET, PL_HOSTFS, PL_DEVICE, PL_INVALID };
enum { V_ALLOW, V_DENY, V_ASK };

#define SBX_MAXP 12
#define SBX_MAXCALLS 16

struct SbxParam { const uint8_t *name; uint32_t nn; const uint8_t *val; uint32_t nv; };
struct SbxCall {
    int tool; const uint8_t *fn; uint32_t nfn;
    SbxParam p[SBX_MAXP]; int np;
    bool malformed;
    bool cut;                 // unterminated: the turn hit its output limit inside the call
};

// Capability profile (policy.py PROFILES): what each placement class may do without a human.
struct SbxPolicy {
    uint32_t gpu, jail, net, hostfs, device, attended;
    uint32_t max_calls, max_jail, max_net, max_turns;
    uint32_t nallow; uint8_t allow[32][64]; uint32_t allow_len[32];   // egress domains (*.x = suffix)
    uint32_t gpu_only;      // GPU-only system: no host jail or network exists; such calls fail with "not available"
};

SBX_HD static inline const SbxParam *sbx_param(const SbxCall &c, const char *name) {
    for (int k = 0; k < c.np; k++) if (sbx_eqs(c.p[k].name, c.p[k].nn, name)) return &c.p[k];
    return 0;
}
SBX_HD static inline long sbx_param_int(const SbxCall &c, const char *name, long dflt) {
    const SbxParam *p = sbx_param(c, name);
    if (!p) return dflt;
    long v; SbxArg a{p->val, p->nv};
    return sh_num(a, &v) ? v : dflt;
}
SBX_HD static inline bool sbx_param_bool(const SbxCall &c, const char *name) {
    const SbxParam *p = sbx_param(c, name);
    return p && sbx_eqs(p->val, p->nv, "true");
}

// find s in [a, b); -1 if absent
SBX_HD static inline int sbx_find(const uint8_t *t, int a, int b, const char *s) {
    int n = (int)sbx_strlen(s);
    for (int i = a; i + n <= b; i++) { int k = 0; while (k < n && t[i + k] == (uint8_t)s[k]) k++; if (k == n) return i; }
    return -1;
}

SBX_HD static inline int sbx_tool_id(const uint8_t *n, uint32_t len) {
    static const char *names[] = {"bash", "read", "write", "edit", "glob", "grep", "list", "todowrite", "webfetch",
                                  "skill", "task", "powershell"};
    for (int k = 0; k < 12; k++) if (sbx_eqs(n, len, names[k])) return k;
    return TOOL_UNKNOWN;
}

// Parse the body of one <tool_call> span text[a, b) (between the special tokens).
SBX_HD static inline void sbx_parse_one(const uint8_t *t, int a, int b, SbxCall *c) {
    c->np = 0; c->malformed = true; c->cut = false; c->tool = TOOL_UNKNOWN; c->fn = t + a; c->nfn = 0;
    int f = sbx_find(t, a, b, "<function=");
    if (f < 0) return;
    int fe = sbx_find(t, f + 10, b, ">");
    if (fe < 0) return;
    c->fn = t + f + 10; c->nfn = (uint32_t)(fe - f - 10);
    c->tool = sbx_tool_id(c->fn, c->nfn);
    int end = sbx_find(t, fe, b, "</function>");
    if (end < 0) end = b;                        // tolerate a missing </function>
    int i = fe + 1;
    while (c->np < SBX_MAXP) {
        int ps = sbx_find(t, i, end, "<parameter=");
        if (ps < 0) break;
        int pe = sbx_find(t, ps + 11, end, ">");
        if (pe < 0) return;
        int vs = pe + 1;
        if (vs < end && t[vs] == '\n') vs++;                       // one leading newline
        int ve = sbx_find(t, vs, end, "</parameter>");
        if (ve < 0) return;
        int v2 = ve;
        if (v2 > vs && t[v2 - 1] == '\n') v2--;                     // one trailing newline
        SbxParam &P = c->p[c->np++];
        P.name = t + ps + 11; P.nn = (uint32_t)(pe - ps - 11); P.val = t + vs; P.nv = (uint32_t)(v2 - vs);
        i = ve + 12;
    }
    c->malformed = false;
}

// LOCAL PATCH (GCPU_QWEN3): Qwen3 emits <tool_call>{"name": "N", "arguments": {"k": "v"}}</tool_call>
// as JSON (not Qwen4's <function>/<parameter> XML). Strings are unescaped IN PLACE (decoded length <=
// encoded length, and no other consumer re-reads these span bytes after parsing).
SBX_HD static inline bool sbx_seq_eq(const uint8_t *t, int a, int n, const char *w) {
    for (int k = 0; k < n; k++) if (t[a + k] != (uint8_t)w[k]) return false;
    return true;
}
SBX_HD static inline bool sbx_json_str(uint8_t *t, int b, int *i, int *s0, int *s1) {
    if (*i >= b || t[*i] != '"') return false;
    int w = *i + 1, r = *i + 1;
    *s0 = w;
    while (r < b) {
        uint8_t ch = t[r];
        if (ch == '"') { *s1 = w; *i = r + 1; return true; }
        if (ch == '\\') {
            r++;
            if (r >= b) return false;
            uint8_t e = t[r];
            if (e == 'n') t[w++] = '\n';
            else if (e == 't') t[w++] = '\t';
            else if (e == 'r') t[w++] = '\r';
            else if (e == 'b') t[w++] = '\b';
            else if (e == 'f') t[w++] = '\f';
            else if (e == '"' || e == '/' || e == '\\') t[w++] = e;
            else if (e == 'u') {
                int cp = 0;
                for (int k = 1; k <= 4; k++) {
                    if (r + k >= b) return false;
                    uint8_t d = t[r + k];
                    int v = (d >= '0' && d <= '9') ? d - '0' : (d >= 'a' && d <= 'f') ? d - 'a' + 10
                        : (d >= 'A' && d <= 'F') ? d - 'A' + 10 : -1;
                    if (v < 0) return false;
                    cp = cp * 16 + v;
                }
                if (cp < 0x80) t[w++] = (uint8_t)cp;
                else if (cp < 0x800) { t[w++] = (uint8_t)(0xC0 | (cp >> 6)); t[w++] = (uint8_t)(0x80 | (cp & 63)); }
                else { t[w++] = (uint8_t)(0xE0 | (cp >> 12)); t[w++] = (uint8_t)(0x80 | ((cp >> 6) & 63));
                       t[w++] = (uint8_t)(0x80 | (cp & 63)); }
                r += 4;
            }
            else return false;
            r++;
            continue;
        }
        t[w++] = ch;
        r++;
    }
    return false;
}
SBX_HD static inline void sbx_json_ws(uint8_t *t, int b, int *i) {
    while (*i < b && (t[*i] == ' ' || t[*i] == '\n' || t[*i] == '\t' || t[*i] == '\r')) (*i)++;
}
SBX_HD static inline void sbx_json_value(uint8_t *t, int b, int *i, int *v0, int *v1) {
    sbx_json_ws(t, b, i);
    if (*i >= b) { *v0 = *v1 = *i; return; }
    if (t[*i] == '"') { sbx_json_str(t, b, i, v0, v1); return; }
    if (t[*i] == '{' || t[*i] == '[') {
        int depth = 0;
        bool instr = false;
        int s0 = *i;
        for (; *i < b; (*i)++) {
            uint8_t ch = t[*i];
            if (instr) { if (ch == '\\') (*i)++; else if (ch == '"') instr = false; continue; }
            if (ch == '"') instr = true;
            else if (ch == '{' || ch == '[') depth++;
            else if (ch == '}' || ch == ']') { depth--; if (!depth) { (*i)++; break; } }
        }
        *v0 = s0; *v1 = *i;
        return;
    }
    int s0 = *i;
    while (*i < b && t[*i] != ',' && t[*i] != '}' && t[*i] != ']' && t[*i] != '\n') (*i)++;
    *v0 = s0; *v1 = *i;
}
SBX_HD static inline void sbx_parse_one_json(uint8_t *t, int a, int b, SbxCall *c) {
    c->np = 0; c->malformed = true; c->cut = false; c->tool = TOOL_UNKNOWN; c->fn = t + a; c->nfn = 0;
    int i = a;
    sbx_json_ws(t, b, &i);
    if (i >= b || t[i] != '{') return;
    i++;
    int name0 = -1, name1 = -1, arg0 = -1, arg1 = -1;
    for (int guard = 0; guard < 8; guard++) {
        sbx_json_ws(t, b, &i);
        int k0, k1;
        if (!sbx_json_str(t, b, &i, &k0, &k1)) break;
        sbx_json_ws(t, b, &i);
        if (i >= b || t[i] != ':') return;
        i++;
        int v0, v1;
        sbx_json_value(t, b, &i, &v0, &v1);
        int kn = k1 - k0;
        if (kn == 4 && sbx_seq_eq(t, k0, 4, "name")) { name0 = v0; name1 = v1; }
        else if (kn == 9 && sbx_seq_eq(t, k0, 9, "arguments")) { arg0 = v0; arg1 = v1; }
        sbx_json_ws(t, b, &i);
        if (i < b && t[i] == ',') { i++; continue; }
        break;
    }
    if (name0 < 0 || name1 <= name0) return;
    c->fn = t + name0; c->nfn = (uint32_t)(name1 - name0);
    c->tool = sbx_tool_id(c->fn, c->nfn);
    if (arg0 >= 0) {
        int j = arg0;
        if (j < arg1 && t[j] == '{') {
            j++;
            while (j < arg1 && c->np < SBX_MAXP) {
                sbx_json_ws(t, arg1, &j);
                if (j >= arg1 || t[j] == '}') break;
                int pk0, pk1, pv0, pv1;
                if (!sbx_json_str(t, arg1, &j, &pk0, &pk1)) break;
                sbx_json_ws(t, arg1, &j);
                if (j >= arg1 || t[j] != ':') break;
                j++;
                sbx_json_value(t, arg1, &j, &pv0, &pv1);
                SbxParam &P = c->p[c->np++];
                P.name = t + pk0; P.nn = (uint32_t)(pk1 - pk0); P.val = t + pv0; P.nv = (uint32_t)(pv1 - pv0);
                sbx_json_ws(t, arg1, &j);
                if (j < arg1 && t[j] == ',') { j++; continue; }
                break;
            }
        }
    }
    c->malformed = false;
}
SBX_HD static inline void sbx_parse_any(uint8_t *t, int a, int b, SbxCall *c) {
#ifdef GCPU_QWEN3
    int h = a;
    while (h < b && (t[h] == ' ' || t[h] == '\n')) h++;
    if (h < b && t[h] == '{') { sbx_parse_one_json(t, h, b, c); return; }
#endif
    sbx_parse_one(t, a, b, c);
}

// Decode a turn and find its tool calls. text must hold the decoded bytes (cap >= 32 * n); returns #calls.
SBX_HD static SBX_NOINLINE int sbx_turn_calls(const SbxTok &T, const int32_t *ids, int n, uint8_t *text, int cap,
                                        SbxCall *calls, int maxc, int *text_len) {
    int o = 0, nc = 0, open_at = -1;
    for (int k = 0; k < n; k++) {
        int32_t id = ids[k];
        if (id == Q4_TC_START) { open_at = o; continue; }
        if (id == Q4_TC_END) {
            if (open_at >= 0 && nc < maxc) sbx_parse_any(text, open_at, o, &calls[nc++]);
            open_at = -1; continue;
        }
        if (id == Q4_IM_END || id == Q4_ENDOFTEXT) continue;
        o += sbx_decode(T, &id, 1, text + o, cap - o);
    }
    if (open_at >= 0 && nc < maxc) {            // an unterminated call (max_new hit): reported as malformed
        sbx_parse_any(text, open_at, o, &calls[nc]);
        calls[nc].cut = true;
        calls[nc++].malformed = true;
    }
    *text_len = o;
    return nc;
}

// ------------------------------------------------------------------ classification of what the GPU cannot run
SBX_HD static inline bool sbx_word_in(const uint8_t *w, uint32_t n, const char *const *list, int m) {
    uint32_t b = n; while (b > 0 && w[b - 1] != '/') b--;       // basename
    for (int k = 0; k < m; k++) if (sbx_eq(w + b, n - b, (const uint8_t *)list[k], sbx_strlen(list[k]))) return true;
    return false;
}

// Is the URL starting at w (after its scheme) a loopback address? The jail has its own loopback interface.
SBX_HD static inline bool sbx_url_loopback(const uint8_t *w, uint32_t n) {
    uint32_t e = 0;
    while (e < n && w[e] != '/' && w[e] != ':' && w[e] != '"' && w[e] != '\'' && w[e] != '?' && w[e] != '#') e++;
    if (sbx_eqs(w, e, "localhost") || sbx_eqs(w, e, "0.0.0.0")) return true;
    if (e >= 4 && sbx_eq(w, 4, (const uint8_t *)"127.", 4)) {           // 127.0.0.0/8: digits and dots only
        for (uint32_t k = 4; k < e; k++) if (!((w[k] >= '0' && w[k] <= '9') || w[k] == '.')) return false;
        return true;
    }
    return n >= 5 && sbx_eq(w, 5, (const uint8_t *)"[::1]", 5);
}

// A shell command the GPU shell declined: JAIL (offline process), NET (needs egress) or DEVICE (host-privileged).
// Conservative on purpose: anything not recognised as network is JAIL, which has no network at all.
// *url_only: NET only because the command mentions a (non-loopback) URL, not because it runs a network tool: such a
// command still runs offline when the policy grants no network (the offline jail cannot reach anything anyway).
SBX_HD static inline int sbx_classify_cmd(const uint8_t *c, uint32_t n, bool *url_only = nullptr) {
    bool tool_net = false, url_net = false, fetch = false, loop_url = false;   // fetch: curl/wget (their target decides)
    static const char *net[] = {"curl", "wget", "ssh", "scp", "rsync", "nc", "ncat", "telnet", "ftp", "nslookup", "dig",
                                "ping", "gh", "glab", "hf", "huggingface-cli", "xet", "apt", "apt-get", "brew", "aria2c", "socat"};
    static const char *dev[] = {"sudo", "su", "doas", "pkexec", "adb", "fastboot", "wsl", "wsl.exe", "systemctl", "service",
                                "launchctl", "crontab", "mount", "umount", "nsenter", "reboot", "shutdown", "mkfs", "insmod",
                                "modprobe", "sysctl", "iptables", "chroot", "nvidia-smi", "docker", "podman"};
    static const char *netsub[][2] = {{"git", "clone"}, {"git", "fetch"}, {"git", "pull"}, {"git", "push"}, {"git", "ls-remote"},
                                      {"pip", "install"}, {"pip3", "install"}, {"npm", "install"}, {"npm", "ci"}, {"npm", "i"},
                                      {"yarn", "add"}, {"pnpm", "install"}, {"cargo", "install"}, {"cargo", "fetch"}, {"go", "get"},
                                      {"uv", "pip"}, {"uv", "add"}, {"uv", "sync"}, {"conda", "install"}};
    int place = PL_JAIL;
    // word scan: split on shell separators, look at the first word of each command and the next word
    uint32_t i = 0;
    const uint8_t *prev = 0; uint32_t np = 0; bool cmd_start = true;
    uint32_t prevmask = 0;     // netsub entries whose first word is `prev` (computed once: per-word rescans were quadratic)
    while (i < n) {
        while (i < n && (c[i] == ' ' || c[i] == '\t')) i++;
        if (i >= n) break;
        if (c[i] == '\n' || c[i] == ';' || c[i] == '|' || c[i] == '&' || c[i] == '(' || c[i] == ')' || c[i] == '`' ||
            (c[i] == '$' && i + 1 < n && c[i + 1] == '(')) { cmd_start = true; i += (c[i] == '$') ? 2 : 1; prev = 0; continue; }
        uint32_t s = i;
        while (i < n && !(c[i] == ' ' || c[i] == '\t' || c[i] == '\n' || c[i] == ';' || c[i] == '|' || c[i] == '&' ||
                          c[i] == '(' || c[i] == ')' || c[i] == '`')) i++;
        const uint8_t *w = c + s; uint32_t wn = i - s;
        // strip simple quotes
        while (wn && (w[0] == '"' || w[0] == '\'')) { w++; wn--; }
        while (wn && (w[wn - 1] == '"' || w[wn - 1] == '\'')) wn--;
        if (sbx_word_in(w, wn, net, (int)(sizeof(net) / sizeof(net[0]))) && cmd_start) {
            place = place < PL_NET ? PL_NET : place;
            static const char *fetchers[] = {"curl", "wget"};
            if (sbx_word_in(w, wn, fetchers, 2)) fetch = true; else tool_net = true;
        }
        if (sbx_word_in(w, wn, dev, (int)(sizeof(dev) / sizeof(dev[0]))) && cmd_start) place = PL_DEVICE;
        if (prev && prevmask) for (unsigned k = 0; k < sizeof(netsub) / sizeof(netsub[0]); k++)
            if (((prevmask >> k) & 1) && sbx_eqs(w, wn, netsub[k][1])) { place = place < PL_NET ? PL_NET : place; tool_net = true; }
        {
            const int h1 = sbx_find(w, 0, (int)wn, "http://"), h2 = sbx_find(w, 0, (int)wn, "https://");
            const int at = h2 >= 0 ? h2 + 8 : h1 >= 0 ? h1 + 7 : -1;
            if (at >= 0 && !sbx_url_loopback(w + at, wn - (uint32_t)at)) { place = place < PL_NET ? PL_NET : place; url_net = true; }
            else if (at >= 0) loop_url = true;
            if (sbx_find(w, 0, (int)wn, "/dev/tcp/") >= 0) { place = place < PL_NET ? PL_NET : place; tool_net = true; }
        }
        bool wrapper = sbx_eqs(w, wn, "timeout") || sbx_eqs(w, wn, "nohup") || sbx_eqs(w, wn, "time") || sbx_eqs(w, wn, "env") ||
                       sbx_eqs(w, wn, "exec") || sbx_eqs(w, wn, "then") || sbx_eqs(w, wn, "do") || sbx_eqs(w, wn, "else");
        prev = cmd_start ? w : prev; np = cmd_start ? wn : np;
        if (cmd_start) { prevmask = 0; for (unsigned k = 0; k < sizeof(netsub) / sizeof(netsub[0]); k++) if (sbx_word_in(w, wn, &netsub[k][0], 1)) prevmask |= 1u << k; }
        cmd_start = wrapper || (wn && w[wn - 1] == '=') ;
    }
    // curl/wget whose every URL is loopback (a local test server): an offline jail has its own loopback
    if (place == PL_NET && fetch && loop_url && !url_net && !tool_net) place = PL_JAIL;
    if (url_only) *url_only = place == PL_NET && url_net && !tool_net && !fetch;
    return place;
}

SBX_HD static inline bool sbx_host_allowed(const SbxPolicy &P, const uint8_t *h, uint32_t n) {
    for (uint32_t k = 0; k < P.nallow; k++) {
        const uint8_t *a = P.allow[k]; uint32_t an = P.allow_len[k];
        if (an >= 2 && a[0] == '*' && a[1] == '.') {
            if (n >= an - 1 && sbx_eq(h + n - (an - 1), an - 1, a + 1, an - 1)) return true;
            if (sbx_eq(h, n, a + 2, an - 2)) return true;
        } else if (sbx_eq(h, n, a, an)) return true;
    }
    return false;
}
// every URL host in s must be allowed (loopback stays inside the agent's own jail)
SBX_HD static inline bool sbx_urls_allowed(const SbxPolicy &P, const uint8_t *s, uint32_t n, const uint8_t **bad, uint32_t *nbad) {
    for (uint32_t i = 0; i + 7 < n; i++) {
        uint32_t st;
        if (sbx_find(s, (int)i, (int)i + 8, "https://") == (int)i) st = i + 8;
        else if (sbx_find(s, (int)i, (int)i + 7, "http://") == (int)i) st = i + 7;
        else continue;
        // authority [st, e); the host is what follows the last '@' (userinfo) up to a ':' (port). A host spelled
        // with anything but letters, digits, '.', '-', '_' is refused: "evil.com#.ok.org", "ok.org@evil.com" and
        // escapes would otherwise pass a suffix check while the client connects elsewhere
        uint32_t e = st;
        while (e < n && s[e] != '/' && s[e] != '"' && s[e] != '\'' && s[e] != ' ' && s[e] != '?' && s[e] != '\n' && s[e] != ')' &&
               s[e] != '#' && s[e] != '\t') e++;
        uint32_t hs = st;
        for (uint32_t k = st; k < e; k++) if (s[k] == '@') hs = k + 1;
        uint32_t he = hs; while (he < e && s[he] != ':') he++;
        const uint8_t *h = s + hs; uint32_t hn = he - hs;
        bool clean = hn > 0;
        for (uint32_t k = 0; k < hn; k++) {
            uint8_t c = h[k];
            clean = clean && ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_');
        }
        if (clean && (sbx_eqs(h, hn, "localhost") || sbx_eqs(h, hn, "127.0.0.1"))) continue;
        if (!clean || !sbx_host_allowed(P, h, hn)) { *bad = s + st; *nbad = e - st; return false; }
        i = e;
    }
    return true;
}

// ------------------------------------------------------------------ executing one call on the GPU
// Result of a call: verdict/placement, and either the output text (GPU or deny) or "escalate".
struct SbxCallResult { int place, verdict; bool escalate; int exit; bool spawn; };

// GPU-only system (no host jail, no network anywhere): the call cannot run at all
SBX_HD static inline void sbx_unavail_text(SbxBuf *o, const char *what, const uint8_t *detail, uint32_t nd) {
    sb_s(o, "Error: not available on this GPU system: "); sb_s(o, what);
    if (nd) sb_put(o, detail, nd);
    sb_s(o, ". This system runs everything on the GPU and has no host processes or network access; use the supported "
            "tools and shell commands (bash builtins, python3, awk, jq, sed, grep, find, ...) instead.");
}
SBX_HD static inline void sbx_deny_text(SbxBuf *o, const char *what, const uint8_t *detail, uint32_t nd) {
    sb_s(o, "Error: blocked by the sandbox policy: "); sb_s(o, what);
    if (nd) { sb_s(o, " ("); sb_put(o, detail, nd); sb_c(o, ')'); }
    sb_s(o, ". This action needs approval from the user; continue without it.");
}

// Run call c. GPU-class calls execute here; others are classified and either denied (text in C->out) or marked
// escalate (the caller sends them to the host jail). sh is the agent's shell state (persistent cwd not kept:
// every bash call starts at /workspace, like opencode).
// skill: /skills/<name>/SKILL.md (opencode's messages; the content is returned too, so the model can use it)
SBX_HD static SBX_NOINLINE int sbx_tool_skill(SbxCtx *C, const uint8_t *name, uint32_t nn) {
    SbxBuf *o = C->out;
    uint8_t *rel = sbx_tmp(C->A, SBX_PATH_MAX);
    uint32_t r = 0;
    bool ok = nn > 0 && nn < 200;
    for (uint32_t k = 0; k < nn && ok; k++) if (name[k] == '/' || SBX_RESERVED(name[k])) ok = false;
    int idx = -1;
    if (ok) {
        rel[r++] = SBX_SKILL_MARK; for (int k = 0; k < 6; k++) rel[r++] = (uint8_t)"skills"[k];
        rel[r++] = '/'; for (uint32_t k = 0; k < nn; k++) rel[r++] = name[k];
        const char *f = "/SKILL.md"; for (int k = 0; f[k]; k++) rel[r++] = (uint8_t)f[k];
        idx = sbx_vfs_lookup(C->V, rel, r);
    }
    if (idx < 0) {
        sb_s(o, "Skill \""); sb_put(o, name, nn); sb_s(o, "\" not found. Available skills: ");
        int found = 0;
        const uint8_t root[7] = {SBX_SKILL_MARK, 's', 'k', 'i', 'l', 'l', 's'};
        for (uint32_t k = 0; k < C->V->n_ino; k++) {
            const SbxInode &I = C->V->ino[k];
            if ((I.flags & (SBX_I_USED | SBX_I_DEAD | SBX_I_DIR)) != (SBX_I_USED | SBX_I_DIR)) continue;
            const uint8_t *pp = C->V->paths + I.path_off;
            if (I.path_len <= 8 || !sbx_eq(pp, 7, root, 7) || pp[7] != '/') continue;
            bool direct = true; for (uint32_t q = 8; q < I.path_len; q++) if (pp[q] == '/') direct = false;
            if (!direct) continue;
            if (found++) sb_s(o, ", ");
            sb_put(o, pp + 8, I.path_len - 8);
        }
        if (!found) sb_s(o, "none");
        return 1;
    }
    sb_s(o, "Launching skill: "); sb_put(o, name, nn);
    sb_s(o, "\n\n<skill_content name=\""); sb_put(o, name, nn); sb_s(o, "\">\n");
    sb_put(o, sbx_vfs_data(C->V, idx), C->V->ino[idx].size);
    sb_s(o, "\n</skill_content>");
    return 0;
}

// task: the child agent's final answer, in opencode's format
SBX_HD static SBX_NOINLINE void sbx_task_result(SbxBuf *o, uint64_t id, const uint8_t *text, uint32_t n) {
    sb_s(o, "<task id=\"agent_"); sb_u(o, id & 0xFFFFFFFFFFFFull); sb_s(o, "\" state=\"completed\">\n<task_result>\n");
    sb_put(o, text, n);
    sb_s(o, "\n</task_result>\n</task>");
}

SBX_HD static SBX_NOINLINE SbxCallResult sbx_run_call(SbxCtx *C, SbxSh *sh, const SbxPolicy &P, const SbxCall &c, int depth = 0,
                                                SbxPs *ps = 0) {
    SbxCallResult r{PL_GPU, V_ALLOW, false, 0, false};
    SbxBuf *o = C->out;
    if (c.malformed || c.tool == TOOL_UNKNOWN) {
        r.place = PL_INVALID;
        if (c.malformed && c.cut)
            sb_s(o, "Error: your reply reached the per-turn output limit before this tool call was complete, so it was not "
                    "run. Write long files in several smaller steps: write the first part, then append the rest with further "
                    "calls (for example bash with cat >> FILE << 'EOF').");
        else if (c.malformed) sb_s(o, "Error: malformed tool call (expected <function=NAME> with <parameter=...> blocks).");
        else { sb_s(o, "Error: unknown tool '"); sb_put(o, c.fn, c.nfn); sb_s(o, "'. Available tools: bash, powershell, read, write, edit, glob, grep, list, todowrite, webfetch, skill, task."); }
        r.exit = 1; return r;
    }
    auto need = [&](const char *name) -> const SbxParam * {
        const SbxParam *p = sbx_param(c, name);
        if (!p) { sb_s(o, "Error: missing required parameter '"); sb_s(o, name); sb_s(o, "'."); }
        return p;
    };
    auto path_ok = [&](const SbxParam *p) -> bool {   // file tools stay in the workspace or the private /tmp
        uint8_t *rel = sbx_tmp(C->A, SBX_PATH_MAX);
        return sbx_path_norm((const uint8_t *)"", 0, p->val, p->nv, rel) >= 0;
    };
    const SbxParam *p;
    switch (c.tool) {
    case TOOL_READ:
        if (!(p = need("filePath"))) { r.exit = 1; return r; }
        if (!path_ok(p)) { r.place = PL_HOSTFS; r.verdict = P.attended ? V_ASK : V_DENY; sbx_deny_text(o, "file outside the workspace", p->val, p->nv); r.exit = 1; return r; }
        r.exit = sbx_tool_read(C, p->val, p->nv, (int)sbx_param_int(c, "offset", 0), (int)sbx_param_int(c, "limit", 0));
        return r;
    case TOOL_WRITE: {
        const SbxParam *d = sbx_param(c, "content");
        if (!(p = need("filePath")) || !d) { if (p && !d) sb_s(o, "Error: missing required parameter 'content'."); r.exit = 1; return r; }
        if (!path_ok(p)) { r.place = PL_HOSTFS; r.verdict = P.attended ? V_ASK : V_DENY; sbx_deny_text(o, "file outside the workspace", p->val, p->nv); r.exit = 1; return r; }
        r.exit = sbx_tool_write(C, p->val, p->nv, d->val, d->nv);
        return r;
    }
    case TOOL_EDIT: {
        const SbxParam *a = sbx_param(c, "oldString"), *b = sbx_param(c, "newString");
        if (!(p = need("filePath")) || !a || !b) { if (p) sb_s(o, "Error: edit needs oldString and newString."); r.exit = 1; return r; }
        if (!path_ok(p)) { r.place = PL_HOSTFS; r.verdict = P.attended ? V_ASK : V_DENY; sbx_deny_text(o, "file outside the workspace", p->val, p->nv); r.exit = 1; return r; }
        r.exit = sbx_tool_edit(C, p->val, p->nv, a->val, a->nv, b->val, b->nv, sbx_param_bool(c, "replaceAll"));
        return r;
    }
    case TOOL_GLOB: {
        if (!(p = need("pattern"))) { r.exit = 1; return r; }
        const SbxParam *d = sbx_param(c, "path");
        r.exit = sbx_tool_glob(C, p->val, p->nv, d ? d->val : (const uint8_t *)"", d ? d->nv : 0);
        return r;
    }
    case TOOL_GREP: {
        if (!(p = need("pattern"))) { r.exit = 1; return r; }
        const SbxParam *d = sbx_param(c, "path"), *inc = sbx_param(c, "include");
        r.exit = sbx_tool_grep(C, p->val, p->nv, d ? d->val : (const uint8_t *)"", d ? d->nv : 0,
                               inc ? inc->val : (const uint8_t *)"", inc ? inc->nv : 0);
        return r;
    }
    case TOOL_LIST: {
        const SbxParam *d = sbx_param(c, "path");
        r.exit = sbx_tool_list(C, d ? d->val : (const uint8_t *)"", d ? d->nv : 0);
        return r;
    }
    case TOOL_TODO: {
        if (!(p = need("todos"))) { r.exit = 1; return r; }
        r.exit = sbx_json_pretty(o, p->val, p->nv);
        return r;
    }
    case TOOL_PWSH: {
        if (!(p = need("command"))) { r.exit = 1; return r; }
        SbxMark M;
        if (ps && sbx_vfs_mark(C->V, C->A, &M)) {
            ps->C = C; ps->ncwd = 0; ps->nvar = 0;
            int st = sbx_ps_run(ps, p->val, p->nv);
            if (st != SBX_UNSUPPORTED && !C->A->oom) { r.exit = st; return r; }
            sbx_vfs_rollback(C->V, &M);
            o->n = 0;
        }
        // there is no PowerShell host outside the GPU: say so (the model can use bash instead)
        r.place = PL_INVALID; r.exit = 1;
        sb_s(o, "Error: this PowerShell command is not supported by the sandbox's GPU PowerShell");
        if (ps && ps->why) { sb_s(o, " ("); sb_s(o, ps->why); sb_c(o, ')'); }
        sb_s(o, ". Supported: Get-ChildItem, Get-Item, Get-Content, Set-Content, Add-Content, Out-File, New-Item, Remove-Item, "
                "Copy-Item, Move-Item, Test-Path, Set-Location, Get-Location, Resolve-Path, Select-String, Select-Object, "
                "Sort-Object, Where-Object { $_.Prop -op value }, Measure-Object, Write-Output, Write-Host, Join-Path, Split-Path. "
                "Use the bash tool to run programs.");
        return r;
    }
    case TOOL_SKILL:
        if (!(p = need("name"))) { r.exit = 1; return r; }
        r.exit = sbx_tool_skill(C, p->val, p->nv);
        return r;
    case TOOL_TASK:
        if (!(p = need("prompt"))) { r.exit = 1; return r; }
        if (depth > 0) { sb_s(o, "Error: a subagent cannot start further subagents."); r.exit = 1; return r; }
        r.spawn = true;                       // the runtime starts a child agent on the same workspace
        return r;
    case TOOL_WEBFETCH: {
        if (!(p = need("url"))) { r.exit = 1; return r; }
        r.place = PL_NET;
        const uint8_t *bad; uint32_t nbad;
        if (P.gpu_only) { r.verdict = V_DENY; sbx_unavail_text(o, "network access (webfetch)", 0, 0); r.exit = 1; return r; }
        if (!P.net) { r.verdict = P.attended ? V_ASK : V_DENY; sbx_deny_text(o, "network access is not granted", 0, 0); r.exit = 1; return r; }
        if (!sbx_urls_allowed(P, p->val, p->nv, &bad, &nbad)) { r.verdict = P.attended ? V_ASK : V_DENY; sbx_deny_text(o, "destination not in the allow-list", bad, nbad); r.exit = 1; return r; }
        r.escalate = true;
        return r;
    }
    case TOOL_BASH: {
        if (!(p = need("command"))) { r.exit = 1; return r; }
        // 1) the GPU shell, exact or nothing (it rolls the workspace back itself when it declines)
        SbxMark M;
        if (sbx_vfs_mark(C->V, C->A, &M)) {
            sh->C = C; sh->ncwd = 0; sh->gpu_only = P.gpu_only != 0;
#if defined(SBX_AGENT_STACK_ROOM) && defined(__CUDA_ARCH__)
            sh->stack_room = SBX_AGENT_STACK_ROOM;   // agentd: from its stack limit and kernel chain (0: SBX_SH_STACK)
#endif
            int st = sbx_sh_run(sh, p->val, p->nv);
            if (st != SBX_UNSUPPORTED && !C->A->oom) { r.exit = st; return r; }
            sbx_vfs_rollback(C->V, &M);
            o->n = 0;
        }
        // 2) needs a real process: classify, apply the capability profile
        bool url_only = false;
        int pl = sbx_classify_cmd(p->val, p->nv, &url_only);
        if (pl == PL_NET && url_only && !P.net) pl = PL_JAIL;     // mentions a URL, runs no network tool: offline jail
        r.place = pl;
        if (P.gpu_only) {     // nothing outside the GPU exists: say which program or construct the GPU cannot run
            r.verdict = V_DENY; r.exit = 1;
            if (pl == PL_NET) sbx_unavail_text(o, "network access", 0, 0);
            else if (sh->why_arg.n) sbx_unavail_text(o, "", sh->why_arg.p, sh->why_arg.n < 64 ? sh->why_arg.n : 64);
            else sbx_unavail_text(o, sh->why ? sh->why : "this command", 0, 0);
            return r;
        }
        if (pl == PL_DEVICE) { r.verdict = P.attended ? V_ASK : V_DENY; sbx_deny_text(o, "host device / privileged command", 0, 0); r.exit = 1; return r; }
        if (pl == PL_NET) {
            const uint8_t *bad; uint32_t nbad;
            if (!P.net) { r.verdict = P.attended ? V_ASK : V_DENY; sbx_deny_text(o, "network access is not granted", 0, 0); r.exit = 1; return r; }
            if (!sbx_urls_allowed(P, p->val, p->nv, &bad, &nbad)) { r.verdict = P.attended ? V_ASK : V_DENY; sbx_deny_text(o, "destination not in the allow-list", bad, nbad); r.exit = 1; return r; }
        } else if (!P.jail) { r.verdict = P.attended ? V_ASK : V_DENY; sbx_deny_text(o, "running host processes is not granted", 0, 0); r.exit = 1; return r; }
        r.escalate = true;
        return r;
    }
    }
    return r;
}

// ------------------------------------------------------------------ RESUME tokens
// Appends to ids (cap): BPE of `text` (one chat-template text segment).
SBX_HD static inline int sbx_seg(const SbxTok &T, const uint8_t *text, int n, int32_t *ids, int at, int cap, int32_t *scratch) {
    if (at + n > cap) return -1;
    return at + sbx_encode(T, text, n, ids + at, scratch);
}

// Opencode-style cap on what the model sees of one tool output.
#define SBX_MAX_RESULT 30000

// ------------------------------------------------------------------ an agent
struct SbxAgent {
    SbxVfs V; SbxArena A; SbxBuf out; SbxCtx C; SbxSh S; SbxPs PS; SbxRe re; int32_t re_scr[8 * SBX_RE_MAXI + 64];
    SbxPolicy P;
    // current turn
    SbxCall calls[SBX_MAXCALLS]; int ncalls, next_call;
    uint8_t *text; int text_len, text_cap;          // decoded turn
    uint8_t *res; uint32_t res_n, res_cap;           // tool outputs of this turn, concatenated
    uint32_t res_off[SBX_MAXCALLS + 1];
    int32_t last_place[SBX_MAXCALLS], last_verdict[SBX_MAXCALLS], last_exit[SBX_MAXCALLS];
    // totals
    uint32_t turns, n_calls, n_gpu, n_jail, n_net, n_denied, n_invalid, n_spawn;
    uint32_t depth;                                  // 0: a task's agent; 1: a subagent (task tool)
};

enum { AG_DONE = 0, AG_ESCALATE = 1, AG_FINAL = 2, AG_SPAWN = 3, AG_ASK = 4 };   // AG_ASK: attended, the user decides

// Set up an agent inside memory [base, base + bytes) (one allocation per agent, host or device).
struct SbxAgentSizes { uint32_t ino; uint64_t data, arena, out, text, res; };
SBX_HD static inline uint64_t sbx_agent_bytes(const SbxAgentSizes &z) {
    return ((sizeof(SbxAgent) + 255) & ~255ull) + z.ino * sizeof(SbxInode) + 2ull * z.ino * 2 * 4 + z.ino * 128ull +
           z.data + z.arena + SBX_ARENA_RESERVE + z.out + z.text + z.res + 16 * 16;
}
SBX_HD static SBX_NOINLINE SbxAgent *sbx_agent_init(uint8_t *base, const SbxAgentSizes &z, const SbxPolicy &P) {
    SbxAgent *g = (SbxAgent *)base;
    uint8_t *p = base + ((sizeof(SbxAgent) + 255) & ~255ull);
    auto take = [&](uint64_t n) { uint8_t *r = p; p += (n + 15) & ~15ull; return r; };
    memset(&g->V, 0, sizeof(SbxVfs));
    g->V.ino_cap = z.ino; g->V.ino = (SbxInode *)take(z.ino * sizeof(SbxInode));
    g->V.hcap = 2 * z.ino; g->V.htab = (uint32_t *)take(2ull * z.ino * 4);
    for (uint32_t k = 0; k < g->V.hcap; k++) g->V.htab[k] = 0;
    g->V.paths_cap = z.ino * 128; g->V.paths = take(z.ino * 128ull);
    g->V.data_cap = z.data; g->V.data = take(z.data);
    g->A.p = take(z.arena + SBX_ARENA_RESERVE); g->A.cap = z.arena; g->A.n = 0; g->A.oom = 0;
    g->out.p = take(z.out); g->out.cap = (uint32_t)z.out; g->out.n = 0; g->out.trunc = 0;
    g->text = take(z.text); g->text_cap = (int)z.text; g->text_len = 0;
    g->res = take(z.res); g->res_cap = (uint32_t)z.res; g->res_n = 0;
    g->C.V = &g->V; g->C.A = &g->A; g->C.out = &g->out; g->C.re = &g->re; g->C.re_scratch = g->re_scr;
    memset(&g->S, 0, sizeof(SbxSh));
    g->P = P;
    g->ncalls = g->next_call = 0;
    g->turns = g->n_calls = g->n_gpu = g->n_jail = g->n_net = g->n_denied = g->n_invalid = g->n_spawn = 0;
    g->depth = 0;
    sbx_vfs_init(&g->V);
    return g;
}

SBX_HD static inline void sbx_agent_shell_env(SbxAgent *g) {
    memset(&g->S, 0, sizeof(SbxSh));
    g->S.C = &g->C;
    sh_setvar(&g->S, (const uint8_t *)"HOME", 4, (const uint8_t *)SBX_ROOT, SBX_ROOT_LEN);
    sh_setvar(&g->S, (const uint8_t *)"PWD", 3, (const uint8_t *)SBX_ROOT, SBX_ROOT_LEN);
    sh_setvar(&g->S, (const uint8_t *)"USER", 4, (const uint8_t *)"agent", 5);
}

// Append one tool output (capped like opencode) to the turn's results.
SBX_HD static inline void sbx_agent_put_result(SbxAgent *g, const uint8_t *d, uint32_t n) {
    const char *note = "\n\n(Output was truncated: it exceeded 30000 characters.)";
    uint32_t keep = n > SBX_MAX_RESULT ? SBX_MAX_RESULT : n;
    // never cut a UTF-8 character in half
    while (keep < n && keep > 0 && (d[keep] & 0xC0) == 0x80) keep--;
    for (uint32_t k = 0; k < keep && g->res_n < g->res_cap; k++) g->res[g->res_n++] = d[k];
    if (keep < n) for (const char *q = note; *q && g->res_n < g->res_cap; q++) g->res[g->res_n++] = (uint8_t)*q;
    g->res_off[g->next_call + 1] = g->res_n;
}

// A finished model turn: parse its calls. Returns the number of tool calls (0 = a final answer).
SBX_HD static SBX_NOINLINE int sbx_agent_begin(SbxAgent *g, const SbxTok &T, const int32_t *ids, int n) {
    g->ncalls = sbx_turn_calls(T, ids, n, g->text, g->text_cap, g->calls, SBX_MAXCALLS, &g->text_len);
    g->next_call = 0; g->res_n = 0; g->res_off[0] = 0;
    g->turns++;
    return g->ncalls;
}

// Run calls until one needs the host. Returns AG_DONE (all results ready) or AG_ESCALATE (g->next_call is the
// call; its command/url is g->calls[g->next_call]).
// Between tool calls (no VFS mark is live): reclaim the bytes of overwritten and deleted files once the data region
// is 3/4 used and at most half of it is live. Uses the (idle) arena as scratch.
SBX_HD static SBX_NOINLINE void sbx_agent_gc(SbxAgent *g) {
    SbxVfs *V = g->C.V;                     // a subagent works on its parent's workspace
    if (V->data_used <= V->data_cap / 4 * 3 || V->data_live > V->data_used / 2) return;
    g->A.n = 0; g->A.oom = 0;
    uint32_t *idx = (uint32_t *)sbx_alloc(&g->A, 4ull * (V->n_ino + 1));
    if (idx) sbx_vfs_compact(V, idx);
    g->A.n = 0; g->A.oom = 0;
}

SBX_HD static SBX_NOINLINE int sbx_agent_step(SbxAgent *g) {
    while (g->next_call < g->ncalls) {
        int k = g->next_call;
        sbx_agent_gc(g);
        g->A.n = 0; g->A.oom = 0; g->out.n = 0; g->out.trunc = 0;
        sbx_agent_shell_env(g);
        g->n_calls++;
#if defined(SBX_CALL_BEGIN) && defined(__CUDA_ARCH__)
        SBX_CALL_BEGIN();   // agentd: this tool call's wall-clock deadline (SBX_CALL_EXPIRED() in long-running parts)
#endif
        SbxCallResult r;
        if (g->P.max_calls && g->n_calls > g->P.max_calls) {
            r = SbxCallResult{PL_INVALID, V_DENY, false, 1};
            sb_s(&g->out, "Error: tool-call budget exhausted for this task.");
        } else r = sbx_run_call(&g->C, &g->S, g->P, g->calls[k], (int)g->depth, &g->PS);
        g->last_place[k] = r.place; g->last_verdict[k] = r.verdict; g->last_exit[k] = r.exit;
        if (r.spawn) { g->n_spawn++; return AG_SPAWN; }   // the runtime answers with sbx_agent_escalation_done
        // attended profile: a shell command or fetch the policy would refuse goes to the user (sbx_agent_asked);
        // g->out holds the reason
        if (r.verdict == V_ASK && (g->calls[k].tool == TOOL_BASH || g->calls[k].tool == TOOL_WEBFETCH)) return AG_ASK;
        if (r.escalate) {
            bool net = r.place == PL_NET;
            uint32_t used = net ? ++g->n_net : ++g->n_jail;
            uint32_t lim = net ? g->P.max_net : g->P.max_jail;
            if (lim && used > lim) {
                g->out.n = 0; sb_s(&g->out, "Error: host execution budget exhausted for this task.");
                g->last_verdict[k] = V_DENY;
            } else return AG_ESCALATE;
        }
        if (r.place == PL_GPU) g->n_gpu++;
        else if (r.place == PL_INVALID) g->n_invalid++;
        if (r.verdict != V_ALLOW) g->n_denied++;
        sbx_agent_put_result(g, g->out.p, g->out.n);
        g->next_call++;
    }
    return AG_DONE;
}

// The user answered an AG_ASK for call g->next_call. allow: the call runs on the host (returns AG_ESCALATE; the
// runtime marks it approved); deny: an error result, and the turn continues.
SBX_HD static SBX_NOINLINE int sbx_agent_asked(SbxAgent *g, bool allow) {
    const int k = g->next_call;
    if (allow) {
        g->last_verdict[k] = V_ALLOW;
        if (g->last_place[k] == PL_NET) g->n_net++; else g->n_jail++;
        return AG_ESCALATE;
    }
    g->last_verdict[k] = V_DENY; g->last_exit[k] = 1; g->n_denied++;
    g->out.n = 0; sb_s(&g->out, "Error: the user denied this action.");
    sbx_agent_put_result(g, g->out.p, g->out.n);
    g->next_call++;
    return sbx_agent_step(g);
}

// The host jail answered the escalated call g->next_call: apply its output (workspace changes were already
// written into g->V by the caller) and continue.
SBX_HD static SBX_NOINLINE int sbx_agent_escalation_done(SbxAgent *g, const uint8_t *out, uint32_t n, int exit) {
    g->last_exit[g->next_call] = exit;
    sbx_agent_put_result(g, out, n);
    g->next_call++;
    return sbx_agent_step(g);
}

// The RESUME tokens for the finished turn (single-threaded encode; agentd uses the block encoder):
//   "\n" | for each result: <|im_start|> "tool\n{result}\n" <|im_end|> "\n" | <|im_start|> "assistant\n" <think> [</think>]
SBX_HD static inline int sbx_agent_resume(SbxAgent *g, const SbxTok &T, bool think, int32_t *ids, int cap, int32_t *scratch,
                                          uint8_t *seg) {
    int at = 0;
    const uint8_t nl = '\n';
    at = sbx_seg(T, &nl, 1, ids, at, cap, scratch);
    for (int k = 0; k < g->ncalls && at >= 0; k++) {
        if (at + 1 > cap) return -1;
        ids[at++] = Q4_IM_START;
        uint32_t a = g->res_off[k], b = g->res_off[k + 1], s = 0;
        seg[s++] = 't'; seg[s++] = 'o'; seg[s++] = 'o'; seg[s++] = 'l'; seg[s++] = '\n';
        for (uint32_t q = a; q < b; q++) seg[s++] = g->res[q];
        seg[s++] = '\n';
        // tool outputs may hold invalid UTF-8: sanitize like a decoder would (U+FFFD)
        uint8_t *clean = seg + s;
        int m = sbx_utf8_sanitize(seg, (int)s, clean);
        at = sbx_seg(T, clean, m, ids, at, cap, scratch);
        if (at < 0 || at + 1 > cap) return -1;
        ids[at++] = Q4_IM_END;
        at = sbx_seg(T, &nl, 1, ids, at, cap, scratch);
    }
    if (at < 0 || at + 3 > cap) return -1;
    ids[at++] = Q4_IM_START;
    const char *as = "assistant\n";
    at = sbx_seg(T, (const uint8_t *)as, 10, ids, at, cap, scratch);
    if (at < 0 || at + 2 > cap) return -1;
    ids[at++] = Q4_THINK;
    if (!think) ids[at++] = Q4_THINK_END;
    return at;
}
