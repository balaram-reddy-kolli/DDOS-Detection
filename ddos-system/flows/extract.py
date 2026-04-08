"""
Flow Feature Extraction Module — converts PCAP files to CIC-DDoS2019
compatible CSV flow features using CICFlowMeter.

This module provides:
1. A Python wrapper around CICFlowMeter CLI
2. A fallback pure-Python flow extractor for basic feature computation
3. Feature validation and alignment with the 77-feature CIC-DDoS2019 schema

Dependencies:
    - CICFlowMeter (Java CLI) must be installed for full 77-feature extraction
    - For fallback mode, only scapy is required

Usage:
    python -m flows.extract --pcap captures/traffic.pcap --output flows/output.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CIC-DDoS2019 Feature Schema (77 features)
# ---------------------------------------------------------------------------

CIC_FEATURES_77 = [
    "Protocol", "Flow Duration",
    "Total Fwd Packets", "Total Backward Packets",
    "Fwd Packets Length Total", "Bwd Packets Length Total",
    "Fwd Packet Length Max", "Fwd Packet Length Min",
    "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std",
    "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean",
    "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean",
    "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags",
    "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s",
    "Packet Length Min", "Packet Length Max",
    "Packet Length Mean", "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count",
    "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Avg Packet Size",
    "Avg Fwd Segment Size", "Avg Bwd Segment Size",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init Fwd Win Bytes", "Init Bwd Win Bytes",
    "Fwd Act Data Packets", "Fwd Seg Size Min",
    "Active Mean", "Active Std",
    "Active Max", "Active Min",
    "Idle Mean", "Idle Std",
    "Idle Max", "Idle Min",
]


# ---------------------------------------------------------------------------
# CICFlowMeter Wrapper (Java CLI)
# ---------------------------------------------------------------------------

def find_cicflowmeter() -> Optional[str]:
    """Locate CICFlowMeter executable on the system."""
    # Common installation paths
    candidates = [
        "CICFlowMeter",
        "cicflowmeter",
        os.path.expanduser("~/CICFlowMeter/bin/CICFlowMeter"),
        "C:\\CICFlowMeter\\bin\\CICFlowMeter.bat",
        "/opt/CICFlowMeter/bin/CICFlowMeter",
    ]
    # Also check environment variable
    env_path = os.environ.get("CICFLOWMETER_PATH")
    if env_path:
        candidates.insert(0, env_path)

    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def extract_with_cicflowmeter(
    pcap_path: str,
    output_dir: str,
    cicflowmeter_path: Optional[str] = None,
) -> Optional[str]:
    """
    Run CICFlowMeter CLI to extract flow features from a PCAP file.

    Returns the path to the generated CSV, or None on failure.
    """
    if cicflowmeter_path is None:
        cicflowmeter_path = find_cicflowmeter()

    if cicflowmeter_path is None:
        logger.warning(
            "CICFlowMeter not found. Install from "
            "https://github.com/ahlashkari/CICFlowMeter "
            "or set CICFLOWMETER_PATH environment variable."
        )
        return None

    os.makedirs(output_dir, exist_ok=True)

    cmd = [cicflowmeter_path, pcap_path, output_dir]
    logger.info("Running CICFlowMeter: %s", " ".join(cmd))

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            logger.error("CICFlowMeter failed: %s", result.stderr)
            return None

        # Find generated CSV
        csv_files = list(Path(output_dir).glob("*.csv"))
        if csv_files:
            latest = max(csv_files, key=lambda p: p.stat().st_mtime)
            logger.info("CICFlowMeter output: %s", latest)
            return str(latest)
        else:
            logger.error("No CSV output from CICFlowMeter")
            return None

    except subprocess.TimeoutExpired:
        logger.error("CICFlowMeter timed out (10 min limit)")
        return None
    except FileNotFoundError:
        logger.error("CICFlowMeter executable not found at: %s", cicflowmeter_path)
        return None


# ---------------------------------------------------------------------------
# Fallback Pure-Python Flow Extractor (basic features)
# ---------------------------------------------------------------------------

@dataclass
class FlowKey:
    """5-tuple flow identifier."""
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int


@dataclass
class FlowRecord:
    """Accumulates packet data for a single flow."""
    key: FlowKey
    start_time: float = 0.0
    end_time: float = 0.0
    fwd_packets: List[int] = field(default_factory=list)
    bwd_packets: List[int] = field(default_factory=list)
    fwd_timestamps: List[float] = field(default_factory=list)
    bwd_timestamps: List[float] = field(default_factory=list)
    fwd_header_lengths: List[int] = field(default_factory=list)
    bwd_header_lengths: List[int] = field(default_factory=list)
    tcp_flags: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    fwd_psh: int = 0
    bwd_psh: int = 0
    fwd_urg: int = 0
    bwd_urg: int = 0
    init_fwd_win: int = -1
    init_bwd_win: int = -1


def _iat_stats(timestamps: List[float]) -> Dict[str, float]:
    """Compute inter-arrival time statistics."""
    if len(timestamps) < 2:
        return {"total": 0, "mean": 0, "std": 0, "max": 0, "min": 0}
    sorted_ts = sorted(timestamps)
    iats = [sorted_ts[i + 1] - sorted_ts[i] for i in range(len(sorted_ts) - 1)]
    return {
        "total": sum(iats),
        "mean": np.mean(iats) if iats else 0,
        "std": np.std(iats) if iats else 0,
        "max": max(iats) if iats else 0,
        "min": min(iats) if iats else 0,
    }


def _pkt_stats(lengths: List[int]) -> Dict[str, float]:
    """Compute packet length statistics."""
    if not lengths:
        return {"total": 0, "max": 0, "min": 0, "mean": 0, "std": 0}
    return {
        "total": sum(lengths),
        "max": max(lengths),
        "min": min(lengths),
        "mean": np.mean(lengths),
        "std": np.std(lengths),
    }


def flow_to_features(flow: FlowRecord) -> Dict[str, float]:
    """Convert a FlowRecord to the 77-feature CIC-DDoS2019 format."""
    duration = max(flow.end_time - flow.start_time, 0) * 1e6  # microseconds
    total_fwd = len(flow.fwd_packets)
    total_bwd = len(flow.bwd_packets)
    total_pkts = total_fwd + total_bwd

    fwd_stats = _pkt_stats(flow.fwd_packets)
    bwd_stats = _pkt_stats(flow.bwd_packets)
    all_lengths = flow.fwd_packets + flow.bwd_packets
    all_stats = _pkt_stats(all_lengths)

    all_timestamps = flow.fwd_timestamps + flow.bwd_timestamps
    flow_iat = _iat_stats(all_timestamps)
    fwd_iat = _iat_stats(flow.fwd_timestamps)
    bwd_iat = _iat_stats(flow.bwd_timestamps)

    flow_bytes = fwd_stats["total"] + bwd_stats["total"]
    duration_s = duration / 1e6 if duration > 0 else 1e-6

    down_up = total_bwd / total_fwd if total_fwd > 0 else 0

    features = {
        "Protocol": float(flow.key.protocol),
        "Flow Duration": duration,
        "Total Fwd Packets": float(total_fwd),
        "Total Backward Packets": float(total_bwd),
        "Fwd Packets Length Total": fwd_stats["total"],
        "Bwd Packets Length Total": bwd_stats["total"],
        "Fwd Packet Length Max": fwd_stats["max"],
        "Fwd Packet Length Min": fwd_stats["min"],
        "Fwd Packet Length Mean": fwd_stats["mean"],
        "Fwd Packet Length Std": fwd_stats["std"],
        "Bwd Packet Length Max": bwd_stats["max"],
        "Bwd Packet Length Min": bwd_stats["min"],
        "Bwd Packet Length Mean": bwd_stats["mean"],
        "Bwd Packet Length Std": bwd_stats["std"],
        "Flow Bytes/s": flow_bytes / duration_s,
        "Flow Packets/s": total_pkts / duration_s,
        "Flow IAT Mean": flow_iat["mean"] * 1e6,
        "Flow IAT Std": flow_iat["std"] * 1e6,
        "Flow IAT Max": flow_iat["max"] * 1e6,
        "Flow IAT Min": flow_iat["min"] * 1e6,
        "Fwd IAT Total": fwd_iat["total"] * 1e6,
        "Fwd IAT Mean": fwd_iat["mean"] * 1e6,
        "Fwd IAT Std": fwd_iat["std"] * 1e6,
        "Fwd IAT Max": fwd_iat["max"] * 1e6,
        "Fwd IAT Min": fwd_iat["min"] * 1e6,
        "Bwd IAT Total": bwd_iat["total"] * 1e6,
        "Bwd IAT Mean": bwd_iat["mean"] * 1e6,
        "Bwd IAT Std": bwd_iat["std"] * 1e6,
        "Bwd IAT Max": bwd_iat["max"] * 1e6,
        "Bwd IAT Min": bwd_iat["min"] * 1e6,
        "Fwd PSH Flags": float(flow.fwd_psh),
        "Bwd PSH Flags": float(flow.bwd_psh),
        "Fwd URG Flags": float(flow.fwd_urg),
        "Bwd URG Flags": float(flow.bwd_urg),
        "Fwd Header Length": float(sum(flow.fwd_header_lengths)),
        "Bwd Header Length": float(sum(flow.bwd_header_lengths)),
        "Fwd Packets/s": total_fwd / duration_s,
        "Bwd Packets/s": total_bwd / duration_s,
        "Packet Length Min": all_stats["min"],
        "Packet Length Max": all_stats["max"],
        "Packet Length Mean": all_stats["mean"],
        "Packet Length Std": all_stats["std"],
        "Packet Length Variance": all_stats["std"] ** 2 if all_stats["std"] else 0,
        "FIN Flag Count": float(flow.tcp_flags.get("FIN", 0)),
        "SYN Flag Count": float(flow.tcp_flags.get("SYN", 0)),
        "RST Flag Count": float(flow.tcp_flags.get("RST", 0)),
        "PSH Flag Count": float(flow.tcp_flags.get("PSH", 0)),
        "ACK Flag Count": float(flow.tcp_flags.get("ACK", 0)),
        "URG Flag Count": float(flow.tcp_flags.get("URG", 0)),
        "CWE Flag Count": float(flow.tcp_flags.get("CWE", 0)),
        "ECE Flag Count": float(flow.tcp_flags.get("ECE", 0)),
        "Down/Up Ratio": down_up,
        "Avg Packet Size": flow_bytes / max(total_pkts, 1),
        "Avg Fwd Segment Size": fwd_stats["mean"],
        "Avg Bwd Segment Size": bwd_stats["mean"],
        "Fwd Avg Bytes/Bulk": 0.0,
        "Fwd Avg Packets/Bulk": 0.0,
        "Fwd Avg Bulk Rate": 0.0,
        "Bwd Avg Bytes/Bulk": 0.0,
        "Bwd Avg Packets/Bulk": 0.0,
        "Bwd Avg Bulk Rate": 0.0,
        "Subflow Fwd Packets": float(total_fwd),
        "Subflow Fwd Bytes": fwd_stats["total"],
        "Subflow Bwd Packets": float(total_bwd),
        "Subflow Bwd Bytes": bwd_stats["total"],
        "Init Fwd Win Bytes": float(flow.init_fwd_win),
        "Init Bwd Win Bytes": float(flow.init_bwd_win),
        "Fwd Act Data Packets": float(sum(1 for p in flow.fwd_packets if p > 0)),
        "Fwd Seg Size Min": float(min(flow.fwd_header_lengths)) if flow.fwd_header_lengths else 0.0,
        "Active Mean": 0.0,
        "Active Std": 0.0,
        "Active Max": 0.0,
        "Active Min": 0.0,
        "Idle Mean": 0.0,
        "Idle Std": 0.0,
        "Idle Max": 0.0,
        "Idle Min": 0.0,
    }
    return features


def extract_flows_from_pcap(pcap_path: str, flow_timeout: float = 120.0) -> List[Dict[str, float]]:
    """
    Parse a PCAP file and extract flow-based features.

    Requires scapy: pip install scapy

    Parameters
    ----------
    pcap_path    : Path to the .pcap / .pcapng file.
    flow_timeout : Max flow duration in seconds before a new flow is started.

    Returns
    -------
    List of feature dictionaries (one per flow).
    """
    try:
        from scapy.all import rdpcap, IP, TCP, UDP
    except ImportError:
        logger.error(
            "scapy is required for fallback flow extraction. "
            "Install with: pip install scapy"
        )
        return []

    logger.info("Reading PCAP: %s", pcap_path)
    packets = rdpcap(pcap_path)
    logger.info("Loaded %d packets", len(packets))

    flows: Dict[str, FlowRecord] = {}

    for pkt in packets:
        if not pkt.haslayer(IP):
            continue

        ip = pkt[IP]
        proto = ip.proto
        src_ip = ip.src
        dst_ip = ip.dst
        src_port = 0
        dst_port = 0
        payload_len = len(ip.payload)
        header_len = ip.ihl * 4
        timestamp = float(pkt.time)

        tcp_flag_set = set()
        win_size = -1

        if pkt.haslayer(TCP):
            tcp = pkt[TCP]
            src_port = tcp.sport
            dst_port = tcp.dport
            payload_len = len(tcp.payload)
            header_len = tcp.dataofs * 4 if tcp.dataofs else 20
            win_size = tcp.window

            flags = tcp.flags
            if flags & 0x01: tcp_flag_set.add("FIN")
            if flags & 0x02: tcp_flag_set.add("SYN")
            if flags & 0x04: tcp_flag_set.add("RST")
            if flags & 0x08: tcp_flag_set.add("PSH")
            if flags & 0x10: tcp_flag_set.add("ACK")
            if flags & 0x20: tcp_flag_set.add("URG")
            if flags & 0x40: tcp_flag_set.add("ECE")
            if flags & 0x80: tcp_flag_set.add("CWE")

        elif pkt.haslayer(UDP):
            udp = pkt[UDP]
            src_port = udp.sport
            dst_port = udp.dport
            payload_len = len(udp.payload)
            header_len = 8

        # Create flow key (bidirectional: canonical ordering)
        if (src_ip, src_port) <= (dst_ip, dst_port):
            fwd = True
            flow_id = f"{src_ip}:{src_port}-{dst_ip}:{dst_port}-{proto}"
            key = FlowKey(src_ip, dst_ip, src_port, dst_port, proto)
        else:
            fwd = False
            flow_id = f"{dst_ip}:{dst_port}-{src_ip}:{src_port}-{proto}"
            key = FlowKey(dst_ip, src_ip, dst_port, src_port, proto)

        # Check for flow timeout
        if flow_id in flows:
            if timestamp - flows[flow_id].start_time > flow_timeout:
                # Close existing flow and start new one
                flow_id = f"{flow_id}-{int(timestamp)}"

        if flow_id not in flows:
            flows[flow_id] = FlowRecord(key=key, start_time=timestamp, end_time=timestamp)

        flow = flows[flow_id]
        flow.end_time = max(flow.end_time, timestamp)

        if fwd:
            flow.fwd_packets.append(payload_len)
            flow.fwd_timestamps.append(timestamp)
            flow.fwd_header_lengths.append(header_len)
            if "PSH" in tcp_flag_set:
                flow.fwd_psh += 1
            if "URG" in tcp_flag_set:
                flow.fwd_urg += 1
            if flow.init_fwd_win == -1 and win_size >= 0:
                flow.init_fwd_win = win_size
        else:
            flow.bwd_packets.append(payload_len)
            flow.bwd_timestamps.append(timestamp)
            flow.bwd_header_lengths.append(header_len)
            if "PSH" in tcp_flag_set:
                flow.bwd_psh += 1
            if "URG" in tcp_flag_set:
                flow.bwd_urg += 1
            if flow.init_bwd_win == -1 and win_size >= 0:
                flow.init_bwd_win = win_size

        for flag_name in tcp_flag_set:
            flow.tcp_flags[flag_name] += 1

    # Convert all flows to feature dicts
    logger.info("Extracted %d flows", len(flows))
    return [flow_to_features(f) for f in flows.values()]


# ---------------------------------------------------------------------------
# Validation & alignment
# ---------------------------------------------------------------------------

def validate_and_align(
    df: pd.DataFrame,
    expected_features: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Validate and align a flow CSV to the expected 77-feature schema.

    Handles:
    - Missing columns (filled with 0.0)
    - Extra columns (dropped)
    - Column reordering
    - Inf/NaN replacement
    """
    if expected_features is None:
        expected_features = CIC_FEATURES_77

    # Add missing columns
    for col in expected_features:
        if col not in df.columns:
            logger.warning("Missing feature column: %s (filled with 0)", col)
            df[col] = 0.0

    # Select and reorder
    df = df[expected_features].copy()

    # Clean values
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return df


# ---------------------------------------------------------------------------
# Main extraction pipeline
# ---------------------------------------------------------------------------

def extract_flows(
    pcap_path: str,
    output_csv: str,
    use_cicflowmeter: bool = True,
    cicflowmeter_path: Optional[str] = None,
    flow_timeout: float = 120.0,
    validate: bool = True,
) -> str:
    """
    Full extraction pipeline: PCAP → flow features → validated CSV.

    Tries CICFlowMeter first, falls back to scapy-based extraction.

    Parameters
    ----------
    pcap_path         : Input PCAP file path.
    output_csv        : Output CSV file path.
    use_cicflowmeter  : Whether to attempt CICFlowMeter first.
    cicflowmeter_path : Explicit path to CICFlowMeter executable.
    flow_timeout      : Flow timeout for fallback extractor (seconds).
    validate          : Whether to validate/align features to 77-column schema.

    Returns
    -------
    Path to the generated CSV file.
    """
    csv_path = None

    # Try CICFlowMeter first
    if use_cicflowmeter:
        output_dir = os.path.dirname(output_csv) or "."
        csv_path = extract_with_cicflowmeter(pcap_path, output_dir, cicflowmeter_path)

    # Fallback to scapy
    if csv_path is None:
        logger.info("Using fallback scapy-based flow extraction")
        flow_features = extract_flows_from_pcap(pcap_path, flow_timeout)

        if not flow_features:
            logger.error("No flows extracted from PCAP")
            # Write empty CSV with headers
            pd.DataFrame(columns=CIC_FEATURES_77).to_csv(output_csv, index=False)
            return output_csv

        df = pd.DataFrame(flow_features)
        csv_path = output_csv
        df.to_csv(csv_path, index=False)

    # Validate and align
    if validate and csv_path:
        df = pd.read_csv(csv_path)
        df = validate_and_align(df)
        df.to_csv(output_csv, index=False)
        logger.info(
            "Wrote validated CSV: %s (%d flows, %d features)",
            output_csv, len(df), df.shape[1],
        )

    return output_csv


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract network flow features from PCAP files"
    )
    parser.add_argument(
        "--pcap", required=True,
        help="Path to input PCAP/PCAPNG file",
    )
    parser.add_argument(
        "--output", default="flows/generated_flows.csv",
        help="Output CSV path (default: flows/generated_flows.csv)",
    )
    parser.add_argument(
        "--cicflowmeter-path", default=None,
        help="Explicit path to CICFlowMeter executable",
    )
    parser.add_argument(
        "--no-cicflowmeter", action="store_true",
        help="Skip CICFlowMeter and use fallback extractor",
    )
    parser.add_argument(
        "--flow-timeout", type=float, default=120.0,
        help="Flow timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--no-validate", action="store_true",
        help="Skip feature validation/alignment",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    output = extract_flows(
        pcap_path=args.pcap,
        output_csv=args.output,
        use_cicflowmeter=not args.no_cicflowmeter,
        cicflowmeter_path=args.cicflowmeter_path,
        flow_timeout=args.flow_timeout,
        validate=not args.no_validate,
    )
    print(f"Flow CSV written to: {output}")


if __name__ == "__main__":
    main()
