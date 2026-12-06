import ctypes
import errno
import os
import socket
import sys


def restrict_sockets():
    library = ctypes.CDLL("libseccomp.so.2")

    class Compare(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                    ("value", ctypes.c_uint64), ("mask", ctypes.c_uint64)]

    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
        ctypes.c_uint, ctypes.POINTER(Compare),
    ]
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_load.argtypes = [ctypes.c_void_p]
    library.seccomp_release.argtypes = [ctypes.c_void_p]
    context = library.seccomp_init(0x7FFF0000)
    if not context:
        raise RuntimeError("could not initialize network sandbox")
    try:
        compare = Compare(0, 1, socket.AF_UNIX, 0)  # SCMP_CMP_NE
        deny = 0x00050000 | errno.EAFNOSUPPORT
        for name in (b"socket", b"socketpair", b"io_uring_setup"):
            count = int(name != b"io_uring_setup")
            call = library.seccomp_syscall_resolve_name(name)
            if call < 0 or library.seccomp_rule_add_array(context, deny, call, count, ctypes.byref(compare)):
                raise RuntimeError("could not install socket filter")
        if library.seccomp_load(context):
            raise RuntimeError("could not activate network sandbox")
    finally:
        library.seccomp_release(context)


if __name__ == "__main__":
    restrict_sockets()
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
