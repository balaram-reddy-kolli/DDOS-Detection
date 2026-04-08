To run the full pipeline (simulate → capture → extract → detect), you need:

Required Software
Wireshark — to capture packets on the loopback interface during the attack simulation. Download here.
CICFlowMeter (or just scapy as a fallback) — to convert the captured .pcap file into the 77-feature CSV. CICFlowMeter requires Java 8+. If you don't install it, the system falls back to a built-in scapy-based extractor.
Full Pipeline Steps (4 terminals)


Terminal 1 — Backend API:
cd c:\files2\DDOS\ddos-system
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

Terminal 2 — Streamlit Dashboard:
cd c:\files2\DDOS\ddos-system
python -m streamlit run frontend/app.py

Terminal 3 — Victim Server (the DDoS target):
cd c:\files2\DDOS\ddos-system
python -m simulation.victim_server --port 8888

Terminal 4 — Attack Simulation:
cd c:\files2\DDOS\ddos-system
python -m simulation.http_flood --target http://127.0.0.1:8888 --threads 50 --duration 60 --rate 100


Wireshark Capture (during the attack):

Open Wireshark → select Loopback (or Npcap Loopback Adapter)
Set capture filter: tcp port 8888
Start capture → run the attack → stop capture
Save as traffic.pcap
Extract Flows → Detect:

In the dashboard's Simulation & Capture tab, enter the .pcap path and click Extract Flow Features
Then upload the resulting CSV in Batch Prediction to get detection results
TL;DR
Without Wireshark: You can still use the dashboard for predictions on the included dataset CSV or manually entered features.
With Wireshark: You get the full loop — live attack → packet capture → flow extraction → ML detection → severity analysis.







# Aggressive GET flood (~5,000 RPS)
python -m simulation.http_flood --target http://127.0.0.1:8888 --profile get_flood --threads 50 --duration 60 --rate 100

# Mixed attack (~10,000 RPS) — most realistic
python -m simulation.http_flood --target http://127.0.0.1:8888 --profile mixed --threads 50 --duration 60 --rate 200

# Slowloris (fewer threads, low rate — connection exhaustion)
python -m simulation.http_flood --target http://127.0.0.1:8888 --profile slowloris --threads 100 --duration 120 --rate 5