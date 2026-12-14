"""Host jail for the tool calls the GPU cannot run itself (JAIL / NET).

Unprivileged: bubblewrap (user+pid+net+ipc+uts+cgroup namespaces), a seccomp
filter written here as raw classic BPF, rlimits, and a wall-clock kill.

The jail sees:
  /usr (read-only toolchain), /workspace (this agent's workspace copy, rw),
  private /tmp and /dev/shm, a minimal /dev (no GPU nodes), its own /proc.
It never sees /home, /mnt, the host /etc (only a fake passwd/group, ld.so.cache
and, in NET mode, CA certs), the host /dev/shm (gcpu lanes live there), other
processes, or the network.  NET mode adds one thing: a relay on 127.0.0.1:3128
bridged over a bind-mounted UNIX socket to the host egress proxy, which enforces
a domain allow-list; there is still no network namespace access.
"""
import json
import os
import signal
import struct
import subprocess
import tempfile
import threading
import time

# ------------------------------------------------------------------ seccomp
# x86_64 syscall numbers denied with EPERM (kernel attack surface an agent
# never needs: namespace/mount/module/keyring/bpf/perf/ptrace/...)
DENY_SYSCALLS = {
    "ptrace": 101, "process_vm_readv": 310, "process_vm_writev": 311,
    "mount": 165, "umount2": 166, "pivot_root": 155, "chroot": 161,
    "swapon": 167, "swapoff": 168, "reboot": 169, "sethostname": 170,
    "setdomainname": 171, "iopl": 172, "ioperm": 173, "init_module": 175,
    "delete_module": 176, "finit_module": 313, "kexec_load": 246,
    "kexec_file_load": 320, "quotactl": 179, "acct": 163, "add_key": 248,
    "request_key": 249, "keyctl": 250, "unshare": 272, "setns": 308,
    "bpf": 321, "perf_event_open": 298, "userfaultfd": 323,
    "open_by_handle_at": 304, "name_to_handle_at": 303, "lookup_dcookie": 212,
    "fsopen": 430, "fsmount": 432, "fsconfig": 431, "move_mount": 429,
    "open_tree": 428, "mount_setattr": 442, "personality": 135,
    "vhangup": 153, "syslog": 103, "settimeofday": 164, "clock_settime": 227,
    "adjtimex": 159, "clock_adjtime": 305, "io_uring_setup": 425,
    "io_uring_enter": 426, "io_uring_register": 427, "pidfd_getfd": 438,
    "kcmp": 312,
}
CLONE_NS_FLAGS = 0x10000000 | 0x20000000 | 0x40000000 | 0x04000000 | 0x08000000 | 0x00020000 | 0x02000000 | 0x00000080
# NEWUSER|NEWPID|NEWNET|NEWUTS|NEWIPC|NEWNS|NEWCGROUP|NEWTIME

BPF_LD, BPF_W, BPF_ABS, BPF_JMP, BPF_JEQ, BPF_JGT, BPF_JGE, BPF_JSET, BPF_K, BPF_RET = 0x00, 0x00, 0x20, 0x05, 0x10, 0x20, 0x30, 0x40, 0x00, 0x06
AUDIT_ARCH_X86_64 = 0xC000003E
RET_ALLOW, RET_KILL = 0x7FFF0000, 0x80000000
RET_EPERM = 0x00050000 | 1


def _ins(code, jt, jf, k):
    return struct.pack("HBBI", code, jt, jf, k)


def seccomp_bpf(profile="allow"):
    """Classic BPF for the jail. profile "allow" (default): allow-list, see seccomp_allow_bpf(); "deny": the
    original denylist (kill on foreign arch or x32, EPERM on DENY_SYSCALLS and on clone/clone3 with namespace
    flags, allow everything else), kept as a fallback."""
    if profile == "allow":
        return seccomp_allow_bpf()
    if profile != "deny":
        raise ValueError("seccomp profile must be 'allow' or 'deny'")
    prog = []
    prog.append(_ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 4))           # arch
    prog.append(_ins(BPF_JMP | BPF_JEQ | BPF_K, 1, 0, AUDIT_ARCH_X86_64))
    prog.append(_ins(BPF_RET | BPF_K, 0, 0, RET_KILL))
    prog.append(_ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 0))           # nr
    prog.append(_ins(BPF_JMP | BPF_JGE | BPF_K, 0, 1, 0x40000000)) # x32 ABI
    prog.append(_ins(BPF_RET | BPF_K, 0, 0, RET_KILL))
    # clone(flags=arg0): deny namespace creation; clone3 takes a struct -> deny outright
    prog.append(_ins(BPF_JMP | BPF_JEQ | BPF_K, 0, 3, 56))         # clone
    prog.append(_ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 16))          # args[0] low 32
    prog.append(_ins(BPF_JMP | BPF_JSET | BPF_K, 0, 1, CLONE_NS_FLAGS))
    prog.append(_ins(BPF_RET | BPF_K, 0, 0, RET_EPERM))
    prog.append(_ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 0))           # reload nr
    nrs = sorted(set(DENY_SYSCALLS.values()) | {435})              # 435 = clone3 (ENOSYS-safe: libc falls back)
    for i, nr in enumerate(nrs):
        prog.append(_ins(BPF_JMP | BPF_JEQ | BPF_K, 0, 1, nr))
        prog.append(_ins(BPF_RET | BPF_K, 0, 0, 0x00050000 | (38 if nr == 435 else 1)))  # clone3 -> ENOSYS
    prog.append(_ins(BPF_RET | BPF_K, 0, 0, RET_ALLOW))
    return b"".join(prog)


# Allow-list profile (the default). Derived empirically: tests/seccomp_derive.py ran the 545 recorded bash
# calls the placement sends to the jail, a synthetic build/test workload (coreutils, grep/sed/awk/find/perl,
# tar/gzip/xz/bzip2/zip, python3 with threads/processes/asyncio/sockets/mmap/sqlite/venv, git, gcc/g++/make/
# cmake, javac/java) and NET-mode calls through the egress proxy under strace, and kept every syscall the
# jailed processes made (136 distinct, results/seccomp_derive.json: all allowed except socket, which
# is family-filtered, and clone3, which gets ENOSYS) ...
ALLOW_OBSERVED = {
    "listxattr": 194,
    "read": 0, "write": 1, "open": 2, "close": 3, "stat": 4, "fstat": 5, "lstat": 6, "poll": 7, "lseek": 8,
    "mmap": 9, "mprotect": 10, "munmap": 11, "brk": 12, "rt_sigaction": 13, "rt_sigprocmask": 14, "rt_sigreturn": 15,
    "ioctl": 16, "pread64": 17, "writev": 20, "access": 21, "sched_yield": 24, "mremap": 25, "madvise": 28,
    "dup": 32, "dup2": 33, "nanosleep": 35, "setitimer": 38, "getpid": 39, "sendfile": 40, "connect": 42,
    "sendto": 44, "recvfrom": 45, "shutdown": 48, "bind": 49, "listen": 50, "getsockname": 51, "getpeername": 52,
    "socketpair": 53, "setsockopt": 54, "getsockopt": 55, "clone": 56, "vfork": 58, "execve": 59, "exit": 60,
    "wait4": 61, "kill": 62, "uname": 63, "fcntl": 72, "flock": 73, "fsync": 74, "ftruncate": 77, "getcwd": 79,
    "chdir": 80, "fchdir": 81, "rename": 82, "mkdir": 83, "rmdir": 84, "creat": 85, "link": 86, "unlink": 87,
    "symlink": 88, "readlink": 89, "chmod": 90, "fchmod": 91, "fchown": 93, "umask": 95, "getrusage": 98,
    "sysinfo": 99, "getuid": 102, "getgid": 104, "geteuid": 107, "getegid": 108, "setpgid": 109, "getppid": 110,
    "getpgrp": 111, "setsid": 112, "getgroups": 115, "getresuid": 118, "getresgid": 120, "rt_sigsuspend": 130,
    "sigaltstack": 131, "statfs": 137, "fstatfs": 138, "getpriority": 140, "setpriority": 141, "prctl": 157,
    "arch_prctl": 158, "sync": 162, "gettid": 186, "fsetxattr": 190, "getxattr": 191, "lgetxattr": 192,
    "fgetxattr": 193, "futex": 202, "sched_getaffinity": 204, "getdents64": 217, "set_tid_address": 218,
    "fadvise64": 221, "timer_create": 222, "timer_settime": 223, "clock_getres": 229, "clock_nanosleep": 230,
    "exit_group": 231, "epoll_ctl": 233, "tgkill": 234, "waitid": 247, "ioprio_set": 251, "openat": 257,
    "mkdirat": 258, "newfstatat": 262, "unlinkat": 263, "symlinkat": 266, "readlinkat": 267, "fchmodat": 268,
    "pselect6": 270, "set_robust_list": 273, "utimensat": 280, "epoll_pwait": 281, "accept4": 288, "eventfd2": 290,
    "epoll_create1": 291, "pipe2": 293, "prlimit64": 302, "sched_setattr": 314, "sched_getattr": 315,
    "renameat2": 316, "seccomp": 317, "getrandom": 318, "rseq": 334, "faccessat2": 439,
}
# ... plus syscalls the same tool families make on other versions/distros (newer glibc/coreutils use statx,
# close_range, copy_file_range; Node/V8 epoll, inotify, memfd, membarrier, pkeys; Python multiprocessing
# sendmsg/recvmsg; Go/Java runtimes timers, signalfd, sched_*). None of them reaches outside the jail's own
# namespaces; SysV IPC is confined by the IPC namespace, set*id/capset cannot gain anything without capabilities.
ALLOW_EXTRA = {
    "setxattr": 188, "lsetxattr": 189, "llistxattr": 195, "flistxattr": 196, "removexattr": 197, "lremovexattr": 198,
    "fremovexattr": 199,
    "pwrite64": 18, "readv": 19, "pipe": 22, "select": 23, "msync": 26, "mincore": 27, "shmget": 29, "shmat": 30,
    "shmctl": 31, "pause": 34, "getitimer": 36, "alarm": 37, "accept": 43, "sendmsg": 46, "recvmsg": 47,
    "semget": 64, "semop": 65, "semctl": 66, "shmdt": 67, "msgget": 68, "msgsnd": 69, "msgrcv": 70, "msgctl": 71,
    "fdatasync": 75, "truncate": 76, "getdents": 78, "chown": 92, "lchown": 94, "gettimeofday": 96, "getrlimit": 97,
    "times": 100, "setuid": 105, "setgid": 106, "setreuid": 113, "setregid": 114, "setgroups": 116, "setresuid": 117,
    "setresgid": 119, "getpgid": 121, "setfsuid": 122, "setfsgid": 123, "getsid": 124, "capget": 125, "capset": 126,
    "rt_sigpending": 127, "rt_sigtimedwait": 128, "rt_sigqueueinfo": 129, "utime": 132, "mknod": 133,
    "sched_setparam": 142, "sched_getparam": 143, "sched_setscheduler": 144, "sched_getscheduler": 145,
    "sched_get_priority_max": 146, "sched_get_priority_min": 147, "sched_rr_get_interval": 148, "mlock": 149,
    "munlock": 150, "mlockall": 151, "munlockall": 152, "setrlimit": 160, "readahead": 187, "tkill": 200,
    "time": 201, "sched_setaffinity": 203, "epoll_create": 213, "restart_syscall": 219, "semtimedop": 220,
    "clock_gettime": 228, "epoll_wait": 232, "utimes": 235, "get_mempolicy": 239, "ioprio_get": 252,
    "inotify_init": 253, "inotify_add_watch": 254, "inotify_rm_watch": 255, "mknodat": 259, "fchownat": 260,
    "futimesat": 261, "renameat": 264, "linkat": 265, "faccessat": 269, "get_robust_list": 274, "splice": 275,
    "tee": 276, "sync_file_range": 277, "vmsplice": 278, "signalfd": 282, "timerfd_create": 283, "eventfd": 284,
    "fallocate": 285, "timerfd_settime": 286, "timerfd_gettime": 287, "signalfd4": 289, "dup3": 292,
    "inotify_init1": 294, "preadv": 295, "pwritev": 296, "rt_tgsigqueueinfo": 297, "recvmmsg": 299, "syncfs": 306,
    "sendmmsg": 307, "getcpu": 309, "memfd_create": 319, "execveat": 322, "membarrier": 324, "mlock2": 325,
    "copy_file_range": 326, "preadv2": 327, "pwritev2": 328, "pkey_mprotect": 329, "pkey_alloc": 330,
    "pkey_free": 331, "statx": 332, "pidfd_send_signal": 424, "pidfd_open": 434, "close_range": 436, "openat2": 437,
    "epoll_pwait2": 441,
}
ALLOW_SYSCALLS = {**ALLOW_OBSERVED, **ALLOW_EXTRA}
# Never legitimate in a jail and historically used for kernel/host attacks: the process is killed.
# (Everything else not allowed gets EPERM, e.g. ptrace, mount, bpf, perf_event_open, unshare, keyctl, io_uring,
# so tools that probe for them fail gracefully.)
KILL_SYSCALLS = {
    "uselib": 134, "_sysctl": 156, "reboot": 169, "swapon": 167, "swapoff": 168, "iopl": 172, "ioperm": 173,
    "create_module": 174, "init_module": 175, "delete_module": 176, "get_kernel_syms": 177, "query_module": 178,
    "nfsservctl": 180, "lookup_dcookie": 212, "kexec_load": 246, "open_by_handle_at": 304, "finit_module": 313,
    "kexec_file_load": 320,
}
SOCKET_FAMILIES = (1, 2, 10)     # AF_UNIX, AF_INET, AF_INET6; AF_NETLINK (16) only for NETLINK_ROUTE (getaddrinfo)
MAX_KNOWN_NR = 450               # newer syscalls (unknown to this profile) get ENOSYS so libc falls back
EPERM, ENOSYS, EAFNOSUPPORT = 1, 38, 97


def seccomp_allow_bpf():
    """Classic BPF allow-list: kill on foreign arch or x32; clone with namespace flags -> EPERM; clone3 -> ENOSYS
    (libc falls back to clone, whose flags we can check); socket() only for AF_UNIX/INET/INET6 and NETLINK_ROUTE
    (else EAFNOSUPPORT); ALLOW_SYSCALLS allowed; KILL_SYSCALLS kill the process; every other syscall EPERM
    (ENOSYS above MAX_KNOWN_NR)."""
    errno = lambda e: 0x00050000 | e
    p = [
        _ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 4),                    # 0  arch
        _ins(BPF_JMP | BPF_JEQ | BPF_K, 1, 0, AUDIT_ARCH_X86_64),   # 1
        _ins(BPF_RET | BPF_K, 0, 0, RET_KILL),                      # 2
        _ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 0),                    # 3  nr
        _ins(BPF_JMP | BPF_JGE | BPF_K, 0, 1, 0x40000000),          # 4  x32 ABI
        _ins(BPF_RET | BPF_K, 0, 0, RET_KILL),                      # 5
        _ins(BPF_JMP | BPF_JEQ | BPF_K, 0, 4, 56),                  # 6  clone(flags = args[0])
        _ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 16),                   # 7
        _ins(BPF_JMP | BPF_JSET | BPF_K, 0, 1, CLONE_NS_FLAGS),     # 8
        _ins(BPF_RET | BPF_K, 0, 0, errno(EPERM)),                  # 9
        _ins(BPF_RET | BPF_K, 0, 0, RET_ALLOW),                     # 10
        _ins(BPF_JMP | BPF_JEQ | BPF_K, 0, 1, 435),                 # 11 clone3: a struct we cannot inspect
        _ins(BPF_RET | BPF_K, 0, 0, errno(ENOSYS)),                 # 12
        _ins(BPF_JMP | BPF_JEQ | BPF_K, 0, 9, 41),                  # 13 socket(domain, type, protocol)
        _ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 16),                   # 14 domain
        _ins(BPF_JMP | BPF_JEQ | BPF_K, 5, 0, SOCKET_FAMILIES[0]),  # 15 -> 21
        _ins(BPF_JMP | BPF_JEQ | BPF_K, 4, 0, SOCKET_FAMILIES[1]),  # 16 -> 21
        _ins(BPF_JMP | BPF_JEQ | BPF_K, 3, 0, SOCKET_FAMILIES[2]),  # 17 -> 21
        _ins(BPF_JMP | BPF_JEQ | BPF_K, 0, 3, 16),                  # 18 AF_NETLINK? else -> 22
        _ins(BPF_LD | BPF_W | BPF_ABS, 0, 0, 32),                   # 19 protocol
        _ins(BPF_JMP | BPF_JEQ | BPF_K, 0, 1, 0),                   # 20 NETLINK_ROUTE? else -> 22
        _ins(BPF_RET | BPF_K, 0, 0, RET_ALLOW),                     # 21
        _ins(BPF_RET | BPF_K, 0, 0, errno(EAFNOSUPPORT)),           # 22
    ]
    for nr in sorted(set(ALLOW_SYSCALLS.values())):                 # 23... (A = nr on every path that gets here)
        p += [_ins(BPF_JMP | BPF_JEQ | BPF_K, 0, 1, nr), _ins(BPF_RET | BPF_K, 0, 0, RET_ALLOW)]
    for nr in sorted(set(KILL_SYSCALLS.values())):
        p += [_ins(BPF_JMP | BPF_JEQ | BPF_K, 0, 1, nr), _ins(BPF_RET | BPF_K, 0, 0, RET_KILL)]
    p += [_ins(BPF_JMP | BPF_JGT | BPF_K, 0, 1, MAX_KNOWN_NR), _ins(BPF_RET | BPF_K, 0, 0, errno(ENOSYS)),
          _ins(BPF_RET | BPF_K, 0, 0, errno(EPERM))]
    assert len(p) < 4096
    return b"".join(p)


# ------------------------------------------------------------------ relay
RELAY = r'''
import os, socket, threading, sys
S = sys.argv[1]
def pump(a, b):
    try:
        while True:
            d = a.recv(65536)
            if not d: break
            b.sendall(d)
    except OSError: pass
    finally:
        for x in (a, b):
            try: x.shutdown(socket.SHUT_RDWR)
            except OSError: pass
def serve(c):
    u = socket.socket(socket.AF_UNIX); u.connect(S)
    threading.Thread(target=pump, args=(c, u), daemon=True).start(); pump(u, c)
l = socket.socket(); l.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
l.bind(("127.0.0.1", 3128)); l.listen(64)
open("/tmp/.relay_ready", "w").close()
while True:
    c, _ = l.accept(); threading.Thread(target=serve, args=(c,), daemon=True).start()
'''

SYNC = r'''
import hashlib, json, os, sys, tarfile
S = sys.argv[1]
inh = json.load(open(os.path.join(S, "in.json")))
files, dirs, changed = [], [], []
for root, ds, fs in os.walk(".", followlinks=False):
    for d in ds:
        p = os.path.normpath(os.path.join(root, d))
        if os.path.islink(p):
            files.append(p)
        else:
            dirs.append(p)
    for f in fs:
        p = os.path.normpath(os.path.join(root, f))
        files.append(p)
        if os.path.islink(p) or not os.path.isfile(p):
            continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if inh.get(p) != h:
            changed.append(p)
with tarfile.open(os.path.join(S, "out.tar"), "w") as tf:
    for p in changed:
        tf.add(p, recursive=False)
open(os.path.join(S, "list0"), "wb").write(b"\0".join(x.encode("utf-8", "surrogateescape") for x in files))
open(os.path.join(S, "dirs0"), "wb").write(b"\0".join(x.encode("utf-8", "surrogateescape") for x in dirs))
'''

FAKE_PASSWD = "root:x:0:0::/root:/usr/sbin/nologin\nagent:x:1000:1000:agent:/workspace:/bin/sh\nnobody:x:65534:65534::/nonexistent:/usr/sbin/nologin\n"
FAKE_GROUP = "root:x:0:\nagent:x:1000:\nnogroup:x:65534:\n"


NPROC_CACHE_S = 1.0               # Jail._uid_tasks() cache lifetime
_NPROC_LOCK = threading.Lock()
_NPROC_CACHE = [-1e9, 0]           # (monotonic time, thread count)


class Jail:
    """One agent's host jail.  Stateless between calls: each run() gets a
    snapshot of the agent's workspace (exported from the GPU VFS), runs the
    command on a size-limited tmpfs copy, and returns only the files it
    changed and the ones it deleted, to be applied back to the VFS."""

    def __init__(self, net_sock=None, limits=None, seccomp="allow"):
        """seccomp: "allow" (default, allow-list) or "deny" (the original denylist)."""
        self.net_sock = net_sock
        self.seccomp = seccomp
        # GCPU_JAIL_NO_USERNS=1: hosts where AppArmor denies unprivileged user
        # namespaces (kernel.apparmor_restrict_unprivileged_userns=1, e.g. X99)
        # cannot run jail.py's outer `unshare --user` wrapper, which silently
        # fails every exec with exit=1.  In fallback mode bwrap runs directly
        # (setuid helper supplies the namespaces) and the workspace is a plain
        # directory instead of a size-limited tmpfs.  Namespaces, seccomp BPF,
        # rlimits and the fake /etc are unchanged; only the per-jail disk cap
        # is lost.  Runs under this mode must be labelled jail_fallback.
        self.userns = os.environ.get("GCPU_JAIL_NO_USERNS", "0") != "1"
        self.lim = dict(nproc=256, as_bytes=8 << 30, cpu_s=120, fsize=1 << 30, nofile=1024, wall_s=120,
                        disk="1g")
        self.lim.update(limits or {})
        self._tmp = tempfile.mkdtemp(prefix="gcpu-jail-")
        for name, body in (("passwd", FAKE_PASSWD), ("group", FAKE_GROUP), ("bpf", None), ("relay.py", RELAY)):
            with open(os.path.join(self._tmp, name), "wb") as f:
                f.write(seccomp_bpf(seccomp) if body is None else body.encode())
        self.mnt = os.path.join(self._tmp, "ws")
        os.mkdir(self.mnt)

    def argv(self, cmd, seccomp_fd, shell="/bin/sh"):
        # Popen(env={}) below means PATH is the exec default (/bin:/usr/bin): a
        # host-local bwrap (~/.local, e.g. WSL without sudo) is invisible.
        # GCPU_BWRAP pins the absolute path; default behavior unchanged.
        a = [os.environ.get("GCPU_BWRAP", "bwrap"), "--unshare-all", "--die-with-parent", "--new-session",
             "--uid", "1000", "--gid", "1000", "--hostname", "agent",
             "--ro-bind", "/usr", "/usr",
             "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
             "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
             "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
             "--ro-bind", "/etc/alternatives", "/etc/alternatives",
             "--ro-bind", os.path.join(self._tmp, "passwd"), "/etc/passwd",
             "--ro-bind", os.path.join(self._tmp, "group"), "/etc/group",
             "--proc", "/proc", "--dev", "/dev",
             "--tmpfs", "/tmp", "--tmpfs", "/dev/shm", "--tmpfs", "/run",
             "--bind", self.mnt, "/workspace", "--chdir", "/workspace",
             "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
             "--setenv", "HOME", "/workspace", "--setenv", "TMPDIR", "/tmp",
             "--setenv", "LANG", "C.UTF-8", "--setenv", "USER", "agent",
             "--seccomp", str(seccomp_fd)]
        script = cmd
        if self.net_sock:
            a += ["--ro-bind", "/etc/ssl", "/etc/ssl", "--ro-bind", self.net_sock, "/run/egress.sock",
                  "--ro-bind", os.path.join(self._tmp, "relay.py"), "/run/relay.py"]
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY"):
                a += ["--setenv", k, "http://127.0.0.1:3128"]
            script = ("/usr/bin/python3 -I /run/relay.py /run/egress.sock >/dev/null 2>&1 & "
                      "i=0; while [ ! -e /tmp/.relay_ready ] && [ $i -lt 100 ]; do sleep 0.02; i=$((i+1)); done; "
                      + cmd)
        return a + ["--", shell, "-c", script]

    @staticmethod
    def _uid_tasks():
        """Threads currently owned by our uid: RLIMIT_NPROC counts all of them
        (in every user namespace level), so the jail's allowance is added on top.
        Cheap and thread-safe (jail_worker runs calls concurrently): /proc/<pid> is
        filtered by its owner (one stat each) and only our processes' /proc/<pid>/stat
        is read (num_threads); the count is cached for NPROC_CACHE_S. A stale count
        moves the uid-wide limit by the tasks that started or exited within that
        window: it stays a hard bound, and an undercount only makes it stricter
        (as does a non-dumpable process of ours, whose /proc dir is owned by root)."""
        now = time.monotonic()
        with _NPROC_LOCK:
            if now - _NPROC_CACHE[0] < NPROC_CACHE_S:
                return _NPROC_CACHE[1]
            uid, n = os.getuid(), 0
            with os.scandir("/proc") as it:
                for e in it:
                    if not e.name.isdigit():
                        continue
                    try:
                        if e.stat(follow_symlinks=False).st_uid != uid:
                            continue
                        with open("/proc/%s/stat" % e.name, "rb") as f:
                            s = f.read()
                        n += int(s[s.rindex(b")") + 2:].split()[17])    # field 20: num_threads
                    except (OSError, ValueError, IndexError):
                        continue
            _NPROC_CACHE[0], _NPROC_CACHE[1] = time.monotonic(), n
            return n

    # the outer stage runs as root of a fresh user+mount namespace (= our uid
    # on the host): it mounts the size-limited tmpfs, unpacks the snapshot,
    # runs bwrap under rlimits, then packs the changed files back out
    OUTER = r'''
M=$1; S=$2; Q=$3; shift 3
mount -t tmpfs -o size=$Q,mode=0755 tmpfs "$M" || exit 125
tar -xf "$S/in.tar" -C "$M" 2>/dev/null
"$@"
rc=$?
# changed = new paths or different content (mtimes cannot be trusted: mv/cp -p/touch -d keep or forge them)
cd "$M" && /usr/bin/python3 -I "$S/sync.py" "$S"
exit $rc
'''

    def run(self, cmd, files=None, stdin=b"", shell="/bin/sh", dirs=()):
        """files: {relpath: bytes} workspace snapshot.  Returns exit/out/err/wall/
        killed plus changed {relpath: bytes} and deleted [relpath]."""
        import io
        import tarfile
        L = self.lim
        stage = tempfile.mkdtemp(prefix="stage-", dir=self._tmp)
        files = files or {}
        t_old = time.time() - 3600
        with tarfile.open(os.path.join(stage, "in.tar"), "w") as tf:
            parents = set()
            for path in files:
                parts = path.split("/")[:-1]
                for k in range(1, len(parts) + 1):
                    parents.add("/".join(parts[:k]))
            dirs = sorted(set(dirs) | parents)
            for path in dirs:
                ti = tarfile.TarInfo(path)
                ti.type, ti.mtime, ti.mode = tarfile.DIRTYPE, t_old, 0o755
                tf.addfile(ti)
            for path, data in files.items():
                ti = tarfile.TarInfo(path)
                ti.size, ti.mtime, ti.mode = len(data), t_old, 0o644
                tf.addfile(ti, io.BytesIO(data))
        import hashlib
        json.dump({p: hashlib.sha256(d).hexdigest() for p, d in files.items()}, open(os.path.join(stage, "in.json"), "w"))
        open(os.path.join(stage, "sync.py"), "w").write(SYNC)
        open(os.path.join(stage, "marker"), "w").close()
        os.utime(os.path.join(stage, "marker"), (t_old + 1, t_old + 1))
        fd = os.open(os.path.join(self._tmp, "bpf"), os.O_RDONLY)
        # env -i: bwrap 0.4 has no --clearenv, so the host environment
        # (tokens, proxies, CUDA vars) is dropped before bwrap starts
        inner = ["env", "-i", "prlimit", "--nproc=%d" % (self._uid_tasks() + L["nproc"]),
                 "--as=%d" % L["as_bytes"], "--cpu=%d" % L["cpu_s"], "--fsize=%d" % L["fsize"],
                 "--nofile=%d" % L["nofile"], "--core=0"] + self.argv(cmd, fd, shell)
        if self.userns:
            outer = ["unshare", "--user", "--map-root-user", "--mount", "--", "/bin/sh", "-c", self.OUTER, "outer",
                     self.mnt, stage, L["disk"]] + inner
        else:
            # fallback: no outer userns stage (AppArmor deny) -- unpack the
            # snapshot into the plain workspace dir and run bwrap directly
            subprocess.run(["rm", "-rf", self.mnt])
            os.makedirs(self.mnt)
            with tarfile.open(os.path.join(stage, "in.tar")) as tf:
                tf.extractall(self.mnt, filter="data")
            outer = inner
        t0 = time.time()
        p = subprocess.Popen(outer, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, pass_fds=(fd,), start_new_session=True, env={})
        os.close(fd)
        try:
            out, err = p.communicate(stdin, timeout=L["wall_s"])
            killed = False
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, err = p.communicate()
            killed = True
        if not self.userns:
            # OUTER normally runs sync.py inside the ns with cwd=workspace;
            # do the equivalent on the host for fallback mode
            subprocess.run(["/usr/bin/python3", "-I", os.path.join(stage, "sync.py"), stage],
                           cwd=self.mnt, env={})
        changed, deleted = {}, []
        try:
            with tarfile.open(os.path.join(stage, "out.tar")) as tf:
                for m in tf.getmembers():
                    name = os.path.normpath(m.name)
                    if name.startswith("..") or os.path.isabs(name) or not m.isfile():
                        continue        # never trust paths coming out of a jail
                    changed[name] = tf.extractfile(m).read()
            after = {os.path.normpath(x) for x in open(os.path.join(stage, "list0"), "rb").read().decode(
                "utf-8", "replace").split("\0") if x}
            deleted = sorted(set(files) - after)
            dirs_after = sorted(os.path.normpath(x) for x in open(os.path.join(stage, "dirs0"), "rb").read().decode(
                "utf-8", "replace").split("\0") if x)
        except (OSError, tarfile.TarError):
            dirs_after = []
        subprocess.run(["rm", "-rf", stage])
        return {"exit": p.returncode, "out": out.decode("utf-8", "replace"), "err": err.decode("utf-8", "replace"),
                "wall": time.time() - t0, "killed": killed, "changed": changed, "deleted": deleted,
                "dirs": dirs_after}


if __name__ == "__main__":
    import sys
    j = Jail(limits={"disk": "16m"})
    r = j.run(sys.argv[1] if len(sys.argv) > 1 else "id; pwd; ls; cat a.txt; echo new > b.txt; rm c.txt; df -h .",
              files={"a.txt": b"hello\n", "c.txt": b"bye\n", "src/x.py": b"print(1)\n"})
    print(r["out"], r["err"], r["exit"], "%.3fs" % r["wall"], r["changed"], r["deleted"])
