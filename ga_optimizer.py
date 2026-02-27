import random
import copy
import json
import os
import ga_config as config
from model_utils import generate_yolo_yaml, get_model_flops
from train_proxy import train_individual
from fitness import compute_fitness

class Individual:
    def __init__(self, chromosome=None):
        if chromosome is None:
            self.chromosome = self._random_chromosome()
        else:
            self.chromosome = chromosome
        
        self.map50 = 0.0
        self.flops = 0.0
        self.fitness = 0.0
        self.is_evaluated = False

    def _random_chromosome(self):
        gene_list = []
        for key, r in config.GENE_RANGES.items():
            if isinstance(r, list):
                gene_list.append(random.choice(r))
            else:
                gene_list.append(random.uniform(r[0], r[1]))
        return gene_list

    def evaluate(self):
        if self.is_evaluated:
            return
        
        # 1. Get FLOPs (cheap)
        yaml_path = generate_yolo_yaml(self.chromosome)
        self.flops = get_model_flops(yaml_path)
        
        # --- FLOPs GUARD ---
        # Skip training if the model is massive (> 10 GFLOPs)
        # Baseline is ~6.4 GFLOPs. No point 3-epoch training a giant.
        if self.flops > 10.0:
            print(f"Skipping training: {self.flops:.2f} GFLOPs exceeds threshold (10G). Score: 0")
            self.map50 = 0.0
            self.fitness = 0.0
            self.is_evaluated = True
            return

        print(f"Evaluating candidate: {self.chromosome}")
        # 2. Train and get mAP (expensive)
        self.map50, _ = train_individual(self.chromosome)
        
        # 3. Compute Fitness
        self.fitness, _, _ = compute_fitness(self.map50, self.flops)
        self.is_evaluated = True

def crossover(parent1, parent2):
    if random.random() > config.CROSSOVER_PROB:
        return copy.deepcopy(parent1.chromosome), copy.deepcopy(parent2.chromosome)
    
    # Simple one-point crossover
    point = random.randint(1, len(parent1.chromosome) - 2)
    child1_genes = parent1.chromosome[:point] + parent2.chromosome[point:]
    child2_genes = parent2.chromosome[:point] + parent1.chromosome[point:]
    
    return child1_genes, child2_genes

def mutate(chromosome):
    mutated_genes = copy.deepcopy(chromosome)
    for i, (key, r) in enumerate(config.GENE_RANGES.items()):
        if random.random() < config.MUTATION_PROB:
            if isinstance(r, list):
                mutated_genes[i] = random.choice(r)
            else:
                # Add gaussian noise
                scale = (r[1] - r[0]) * 0.1
                mutated_genes[i] += random.gauss(0, scale)
                # Clip
                mutated_genes[i] = max(r[0], min(r[1], mutated_genes[i]))
    return mutated_genes

def tournament_selection(population, k=4):
    selection = random.sample(population, k)
    return max(selection, key=lambda ind: ind.fitness)

def run_ga():
    # Initialize Population
    population = [Individual() for _ in range(config.POPULATION_SIZE)]
    
    history = []
    best_overall = None
    stagnation_count = 0
    
    for gen in range(config.GENERATIONS):
        print(f"\n--- Generation {gen} ---")
        
        # Evaluate Population
        for ind in population:
            ind.evaluate()
        
        # Sort and Find Best
        population.sort(key=lambda x: x.fitness, reverse=True)
        current_best = population[0]
        
        if best_overall is None or current_best.fitness > best_overall.fitness:
            best_overall = copy.deepcopy(current_best)
            stagnation_count = 0
        else:
            stagnation_count += 1
            
        print(f"Gen {gen} Best Fitness: {current_best.fitness:.4f} (mAP: {current_best.map50:.4f}, FLOPs: {current_best.flops:.4f} G)")
        
        # Log History
        history.append({
            'generation': gen,
            'best_fitness': current_best.fitness,
            'avg_fitness': sum(ind.fitness for ind in population) / len(population),
            'best_chromosome': current_best.chromosome
        })
        
        # Check Early Stop
        if stagnation_count >= config.EARLY_STOP_PATIENCE:
            print("Early stopping due to stagnation.")
            break
            
        # Breeding
        new_population = population[:config.ELITISM_COUNT] # Elitism
        
        while len(new_population) < config.POPULATION_SIZE:
            p1 = tournament_selection(population, config.TOURNAMENT_SIZE)
            p2 = tournament_selection(population, config.TOURNAMENT_SIZE)
            
            c1_genes, c2_genes = crossover(p1, p2)
            
            new_population.append(Individual(mutate(c1_genes)))
            if len(new_population) < config.POPULATION_SIZE:
                new_population.append(Individual(mutate(c2_genes)))
                
        population = new_population

    # Final Output
    print("\nGA Optimization Complete.")
    print(f"Best Chromosome: {best_overall.chromosome}")
    print(f"Best Fitness: {best_overall.fitness:.4f}")
    
    with open("ga_history.json", "w") as f:
        json.dump(history, f, indent=4)
        
    return best_overall

if __name__ == "__main__":
    run_ga()
