import ctypes, ctypes.util, os, torch
ib = ctypes.CDLL("libibverbs.so.1", use_errno=True)
ib.ibv_get_device_list.restype = ctypes.POINTER(ctypes.c_void_p)
ib.ibv_get_device_name.restype = ctypes.c_char_p; ib.ibv_get_device_name.argtypes=[ctypes.c_void_p]
ib.ibv_open_device.restype = ctypes.c_void_p; ib.ibv_open_device.argtypes=[ctypes.c_void_p]
ib.ibv_alloc_pd.restype = ctypes.c_void_p; ib.ibv_alloc_pd.argtypes=[ctypes.c_void_p]
ib.ibv_reg_mr.restype = ctypes.c_void_p; ib.ibv_reg_mr.argtypes=[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
ib.ibv_reg_dmabuf_mr.restype = ctypes.c_void_p; ib.ibv_reg_dmabuf_mr.argtypes=[ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
n = ctypes.c_int(); lst = ib.ibv_get_device_list(ctypes.byref(n))
names = [ib.ibv_get_device_name(lst[i]).decode() for i in range(n.value)]
print("ibv devices:", names)
dev = [lst[i] for i in range(n.value) if names[i] == os.environ.get("DEV","mlx5_4")][0]
ctx = ib.ibv_open_device(dev); pd = ib.ibv_alloc_pd(ctx); print("ctx", bool(ctx), "pd", bool(pd))
ACC = 1|2|4   # LOCAL_WRITE|REMOTE_WRITE|REMOTE_READ
t = torch.empty(64<<20, dtype=torch.uint8, device="cuda"); ptr = t.data_ptr(); size = t.numel()
# host memory control
h = ctypes.create_string_buffer(1<<20)
mr = ib.ibv_reg_mr(pd, ctypes.addressof(h), 1<<20, ACC); print("ibv_reg_mr host memory :", "OK" if mr else f"FAILED errno={ctypes.get_errno()} {os.strerror(ctypes.get_errno())}")
ctypes.set_errno(0)
mr = ib.ibv_reg_mr(pd, ptr, size, ACC); e = ctypes.get_errno()
print("ibv_reg_mr GPU memory  :", "OK" if mr else f"FAILED errno={e} {os.strerror(e)}")
cuda = ctypes.CDLL("libcuda.so.1"); fd = ctypes.c_int(-1)
# cuMemGetHandleForAddressRange(handle*, dptr, size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD=1, flags=0)
cuda.cuMemGetHandleForAddressRange.argtypes=[ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_int, ctypes.c_ulonglong]
r = cuda.cuMemGetHandleForAddressRange(ctypes.byref(fd), ptr, size, 1, 0); print("dmabuf fd:", r, fd.value)
ctypes.set_errno(0)
mr2 = ib.ibv_reg_dmabuf_mr(pd, 0, size, ptr, fd.value, ACC) if r == 0 else None; e = ctypes.get_errno()
print("ibv_reg_dmabuf_mr GPU  :", "OK" if mr2 else f"FAILED errno={e} {os.strerror(e)}")
