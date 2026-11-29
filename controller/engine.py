import argparse
import os
import time
from kubernetes import client, config
from ml import config as C
from ml.predict import Forecaster

SCALEDOWN_COOLDOWN = int(os.getenv("KS_SCALEDOWN_COOLDOWN", "45"))
THROTTLING_SURGE_THRESHOLD = float(os.getenv("KS_THROTTLING_THRESHOLD", "0.25"))


def get_k8s_api():
    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()
    return client.AppsV1Api()


def scale_deployment(api, namespace, name, replicas):
    body = {"spec": {"replicas": replicas}}
    api.patch_namespaced_deployment_scale(name=name, namespace=namespace, body=body)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=C.STEP)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    api = get_k8s_api()
    forecaster = Forecaster()

    last_scale_down = time.time()
    current_replicas = 1

    print(f"KAPS Controller started. Target: {C.NAMESPACE}/{C.DEPLOYMENT}")
    print(f"Rules: Limit={C.CPU_LIMIT} cores, TargetUtil={C.TARGET_UTIL}, Min={C.MIN_REPLICAS}, Max={C.MAX_REPLICAS}")

    while True:
        try:
            state = forecaster.forecast()
            now = time.time()

            cur = state["replicas"] or current_replicas
            current_replicas = cur

            rec = state["recommended"]
            theta = state["theta"]
            hz_str = " ".join(f"h{h}={v['upper']:.2f}" for h, v in state["horizons"].items())

            action = "HOLD"
            target = cur

            if theta > THROTTLING_SURGE_THRESHOLD and cur < C.MAX_REPLICAS:
                target = min(cur + 2, C.MAX_REPLICAS)
                action = f"BURST_KERNEL_OVERRIDE (theta={theta:.2f})"
            elif rec > cur:
                target = rec
                action = "SCALE_UP_PROACTIVE"
            elif rec < cur:
                if now - last_scale_down > SCALEDOWN_COOLDOWN:
                    target = rec
                    action = "SCALE_DOWN"
                    last_scale_down = now
                else:
                    action = f"COOLDOWN_HOLD ({int(SCALEDOWN_COOLDOWN - (now - last_scale_down))}s)"

            print(
                f"[{state['t']}] u={state['usage']:.3f} thr={theta:.2f} dem={state['demand']:.3f} | "
                f"{hz_str} | cur={cur} target={target} | {action}"
            )

            if target != cur and not args.dry_run:
                scale_deployment(api, C.NAMESPACE, C.DEPLOYMENT, target)
                current_replicas = target

        except Exception as e:
            print(f"Controller cycle error: {e}")

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
