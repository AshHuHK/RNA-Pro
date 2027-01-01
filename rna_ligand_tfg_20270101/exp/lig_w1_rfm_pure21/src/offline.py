"""Local, no network sockets for input preparation. No writes outside this experiment."""
from pathlib import Path
import os,sys,ctypes,errno
W=Path(__file__).resolve().parents[1]
def deny_network():
    import socket
    c=ctypes.CDLL('libseccomp.so.2')
    c.seccomp_init.restype=ctypes.c_void_p
    c.seccomp_init.argtypes=[ctypes.c_uint32]
    c.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p]
    c.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]
    c.seccomp_load.argtypes=[ctypes.c_void_p]
    c.seccomp_release.argtypes=[ctypes.c_void_p]
    ctx=c.seccomp_init(0x7fff0000)
    assert ctx
    for name in (b'socket',b'connect',b'bind',b'listen',b'sendto',b'sendmsg',b'sendmmsg'):
        n=c.seccomp_syscall_resolve_name(name)
        assert n>=0 and c.seccomp_rule_add(ctx,0x00050000 | errno.EPERM,n,0)==0
    assert c.seccomp_load(ctx)==0
    c.seccomp_release(ctx)
    try:socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    except PermissionError:return
    raise AssertionError('socket isolation not active')
def guard(allow,additional=()):
    root=W.parents[2];allowed=tuple(Path(p).resolve() for p in allow)
    allowedlibs=tuple(Path(p).resolve() for p in additional)
    def audit(e,a):
        if e!='open' or not isinstance(a[0],(str,bytes)):return
        p=Path(os.path.abspath(os.fsdecode(a[0])))
        if not p.is_relative_to(root):return
        if p in allowed or p.is_relative_to(W):return
        if any(p.is_relative_to(q) for q in allowedlibs) and p.suffix not in {'.pt','.pth','.cif','.npz','.jsonl','.parquet','.pkl'}:return
        if str(p).startswith(str(Path(sys.prefix))+'/'):return
        raise PermissionError(str(p))
    sys.addaudithook(audit)
