import os, shutil, time, glob
src = r".\results\routing_workload.bin"
out = r".\results\trace_parts"
last = 0; k = len(glob.glob(out + r"\part_*.bin"))
while True:
    try:
        sz = os.path.getsize(src)
        if sz < last - 4096:
            if os.path.exists(out + r"\cur.bin"):
                k += 1; os.replace(out + r"\cur.bin", out + rf"\part_{k}.bin")
        if sz != last:
            shutil.copyfile(src, out + r"\cur.bin")
        last = sz
    except Exception as e:
        pass
    time.sleep(4)
