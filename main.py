"""
main.py
-------
Run the entire project in one command:
    python main.py
"""

import os, sys, subprocess

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

def step(msg):
    print(f"\n{'='*55}")
    print(f"  {msg}")
    print(f"{'='*55}")

def run_step(label, module_path):
    step(label)
    result = subprocess.run(
        [sys.executable, module_path],
        capture_output=False
    )
    if result.returncode != 0:
        print(f"\n❌ Failed at: {label}")
        sys.exit(1)
    print(f"✅ Done: {label}")

def launch_dashboard():
    step("Launching Streamlit Dashboard...")
    print("  Opening at → http://localhost:8501")
    print("  Press Ctrl+C to stop\n")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "app/dashboard.py",
        "--server.headless", "false"
    ])

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════╗
║   Social Media Sentiment Analysis Dashboard      ║
║   Full Pipeline Runner                           ║
╚══════════════════════════════════════════════════╝
    """)

    # Check if model already exists
    model_exists = (
        os.path.exists("models/sentiment_model.pkl") and
        os.path.exists("models/vectorizer.pkl")
    )

    if model_exists:
        print("⚡ Model already trained. Skipping training steps.")
        print("   (Delete models/ folder to retrain)\n")
    else:
        run_step("Step 1 — Generating Dataset",   "src/generate_dataset.py")
        run_step("Step 2 — Training ML Model",    "src/train_model.py")

    launch_dashboard()