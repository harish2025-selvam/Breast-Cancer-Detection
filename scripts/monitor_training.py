"""
Training Monitor
Display real-time training progress
"""

import time
import os
import json
from datetime import datetime

def monitor_training():
    """Monitor training progress"""
    print("\n" + "=" * 80)
    print("TRAINING MONITOR")
    print("=" * 80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("Monitoring output...")
    
    # Wait for metrics file
    while not os.path.exists('training_metrics.json'):
        print("⏳ Waiting for training to complete...", end='\r')
        time.sleep(30)
    
    # Read metrics
    with open('training_metrics.json', 'r') as f:
        metrics = json.load(f)
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE!")
    print("=" * 80)
    
    print(f"\n📊 Overall Test Accuracy: {metrics['overall_accuracy']*100:.2f}%")
    
    print("\n📈 Per-Class Accuracy:")
    for class_name, acc in metrics['per_class_accuracy'].items():
        status = "✅" if acc >= 0.90 else "⚠️"
        print(f"  {status} {class_name:12s}: {acc*100:6.2f}%")
    
    print("\n⚖️  Class Weights Used:")
    for class_idx, weight in metrics['class_weights'].items():
        print(f"  {class_idx}: {float(weight):.3f}")
    
    print("\n📊 Test Distribution:")
    for class_name, count in metrics['test_samples_per_class'].items():
        print(f"  {class_name:12s}: {count:3d} images")
    
    overall = metrics['overall_accuracy']
    if overall >= 0.95:
        print("\n🎉 EXCELLENT RESULTS! (95%+ accuracy)")
    elif overall >= 0.90:
        print("\n🎊 TARGET ACHIEVED! (90%+ accuracy)")
    elif overall >= 0.85:
        print("\n✅ GOOD RESULTS! (85%+ accuracy)")
    else:
        print("\n⚠️  Consider further improvements")
    
    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80 + "\n")

if __name__ == '__main__':
    monitor_training()
