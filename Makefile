IMG ?= kscale/target-app:1.0
CHART := k8s/helm/target-app
REL := target-app

.PHONY: prom build static hpa kaps forward url status smoke

prom:
	helm upgrade --install prometheus prometheus-community/prometheus -f k8s/helm/prometheus-values.yaml

build:
	minikube image build -t $(IMG) app

static hpa kaps:
	helm upgrade --install $(REL) $(CHART) -f $(CHART)/values-$@.yaml
	kubectl rollout status deploy/$(REL) --timeout=120s

forward:
	kubectl port-forward svc/prometheus-server 9090:80

url:
	@echo http://$$(minikube ip):30080

status:
	kubectl get deploy,hpa,pods -l app=$(REL) -o wide

smoke:
	curl -s http://$$(minikube ip):30080/work && echo
	curl -s http://$$(minikube ip):30080/metrics | grep -E '^app_requests_total'

load-train:
	KS_PROFILE=train KS_DURATION=1200 locust -f loadgen/locustfile.py --host=http://$$(minikube ip):30080 --headless

load-wave:
	KS_PROFILE=wave KS_DURATION=600 locust -f loadgen/locustfile.py --host=http://$$(minikube ip):30080 --headless

load-spike:
	KS_PROFILE=spike KS_DURATION=600 locust -f loadgen/locustfile.py --host=http://$$(minikube ip):30080 --headless

controller:
	python3 -m controller.engine
