"""Read-only host AMD SMI clock observer, with per-device PCI identity and timestamps."""
import argparse
import datetime
import json
import signal
import time
from pathlib import Path


def main():
    import amdsmi
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--duration",type=float,default=900)
    parser.add_argument("--interval",type=float,default=.05)
    args=parser.parse_args()
    assert 0.02 <= args.interval <= 2 and 1 <= args.duration <= 1800
    stop=False
    def request_stop(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)
    amdsmi.amdsmi_init()
    try:
        handles=amdsmi.amdsmi_get_processor_handles()
        devices=[(i,amdsmi.amdsmi_get_gpu_device_bdf(h).lower(),h) for i,h in enumerate(handles)]
        assert len(devices)==8, "expected the authorized eight-device rack65 host"
        start=time.monotonic();deadline=start+args.duration;count=0
        with args.out.open("x",encoding="utf-8") as stream:
            stream.write(json.dumps({"kind":"start","interval_seconds":args.interval,
                "duration_bound_seconds":args.duration,"api":"amdsmi_get_gpu_metrics_info",
                "devices":[{"index":i,"bdf":bdf} for i,bdf,_ in devices],
                "timestamp_utc":datetime.datetime.now(datetime.timezone.utc).isoformat()})+"\n")
            while not stop and time.monotonic()<deadline:
                iteration_start=time.monotonic();samples=[]
                for index,bdf,handle in devices:
                    before=time.time_ns()
                    metrics=amdsmi.amdsmi_get_gpu_metrics_info(handle)
                    after=time.time_ns()
                    samples.append({"index":index,"bdf":bdf,"read_started_unix_ns":before,
                        "read_finished_unix_ns":after,
                        **{key:metrics.get(key) for key in (
                            "current_gfxclk","current_gfxclks","current_uclk",
                            "average_gfx_activity","average_umc_activity",
                            "firmware_timestamp","system_clock_counter",
                            "temperature_hotspot","temperature_mem","current_socket_power",
                            "gfxclk_lock_status","ppt_residency_acc","socket_thm_residency_acc")}})
                count+=1
                stream.write(json.dumps({"kind":"sample","sample":count,"devices":samples})+"\n")
                stream.flush()
                time.sleep(max(0,args.interval-(time.monotonic()-iteration_start)))
            stream.write(json.dumps({"kind":"end","samples":count,"stop_signal_received":stop,
                "elapsed_seconds":time.monotonic()-start})+"\n")
    finally:
        amdsmi.amdsmi_shut_down()


if __name__=="__main__":main()
