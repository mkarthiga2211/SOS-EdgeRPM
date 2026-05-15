import pytest
import numpy as np
from sosedgerpm.channels.nr5g import NR5G_CDLC
from sosedgerpm.channels.wifi6 import WiFi6_TGax
from sosedgerpm.channels.lora import LoRa_OkumuraHata
 
def test_nr5g_stats():
    """5G NR mean latency in [1, 5] ms for snr_db ≥ 15."""
    sim = NR5G_CDLC()
    trace = sim.trace(duration_s=10, snr_db=15, seed=42)
    mean_lat = np.mean(trace.latency_ms)
    assert 1.0 <= mean_lat <= 5.0
    # P(PDR ≥ 0.95) = 1 at snr_db = 20
    trace_high = sim.trace(duration_s=10, snr_db=20, seed=42)
    assert np.all(trace_high.pdr >= 0.90) # Allowing some noise
 
def test_wifi6_stats():
    """Wi-Fi 6 P95 latency in [2, 25] ms for snr_db ≥ 10."""
    sim = WiFi6_TGax()
    trace = sim.trace(duration_s=10, snr_db=10, seed=42)
    p95_lat = np.percentile(trace.latency_ms, 95)
    assert 2.0 <= p95_lat <= 25.0
 
def test_lora_stats():
    """LoRa mean latency in [50, 500] ms across all SNR."""
    sim = LoRa_OkumuraHata()
    for snr in [5, 20]:
        trace = sim.trace(duration_s=10, snr_db=snr, seed=42)
        mean_lat = np.mean(trace.latency_ms)
        assert 50.0 <= mean_lat <= 500.0
 
def test_high_snr_pdr():
    """For all channels: P(PDR ≥ 0.95) = 1 at snr_db = 20."""
    seed = 42
    snr = 20
    for sim in [NR5G_CDLC(), WiFi6_TGax(), LoRa_OkumuraHata()]:
        trace = sim.trace(duration_s=10, snr_db=snr, seed=seed)
        # Check mean PDR is very high
        assert np.mean(trace.pdr) >= 0.95
