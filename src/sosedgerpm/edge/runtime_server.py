from flask import Flask, request, jsonify
import time
import numpy as np
import argparse
 
app = Flask(__name__)
 
@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ready"})
 
@app.route('/infer', methods=['POST'])
def infer():
    data = request.json
    # Simulate workload
    time.sleep(0.01) # 10ms
    return jsonify({"y_hat": [0.0], "latency_ms": 10.0})
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", required=True)
    args = parser.parse_args()
    
    port = 5001 if args.tier == "endpi" else 5002 if args.tier == "nearedge" else 5003
    app.run(host='0.0.0.0', port=port)
