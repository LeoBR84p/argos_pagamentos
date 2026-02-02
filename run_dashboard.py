import sys
import os

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from src.dashboard.app import app

if __name__ == "__main__":
    print("Starting Dashboard...")
    app.run(debug=False, port=8050)
