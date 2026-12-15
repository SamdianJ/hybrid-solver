"""Sample GPU occupancy without opening a CUDA context. Redirect stdout to a CSV file."""

import subprocess
import time

query = "utilization.gpu,temperature.gpu,power.draw,clocks.current.sm,memory.used"
fmt = "--format=csv,noheader,nounits"
print("epoch,contexts,util_pct,temp_c,watts,sm_mhz,used_mib", flush=True)
with subprocess.Popen(
    ["nvidia-smi", "-i", "0", "--query-gpu=" + query, fmt, "--loop=4"], stdout=subprocess.PIPE, text=True
) as monitor:
    try:
        for line in monitor.stdout:
            if line.count(",") != 4:
                continue
            pids = subprocess.check_output(
                ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", fmt], text=True
            )
            count = sum(p.isnumeric() for p in pids.split())
            print(round(time.time(), 2), count, line.strip().replace(" ", ""), sep=",", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        monitor.terminate()
