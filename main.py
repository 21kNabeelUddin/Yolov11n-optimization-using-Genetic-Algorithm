import argparse
import ga_config as config
from ga_optimizer import run_ga

def main():
    parser = argparse.ArgumentParser(description="YOLO Nano GA Optimizer")
    parser.add_argument("--demo", action="store_true", help="Run a small demo (2 pop, 2 gen, 1 epoch)")
    args = parser.parse_args()

    if args.demo:
        print("--- RUNNING DEMO MODE ---")
        config.POPULATION_SIZE = 2
        config.GENERATIONS = 2
        config.PROXY_EPOCHS = 1
        config.EARLY_STOP_PATIENCE = 3
        
    best_ind = run_ga()
    
    print("\nOptimization Finished!")
    print(f"Final Best Chromosome: {best_ind.chromosome}")
    print(f"Final mAP50: {best_ind.map50:.4f}")
    print(f"Final FLOPs: {best_ind.flops:.4f} G")

if __name__ == "__main__":
    main()
