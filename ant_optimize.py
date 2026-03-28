#!/usr/bin/env python3
"""ant_optimize - Ant Colony Optimization."""
import argparse, random, math, sys

def aco_tsp(distances, n_ants=20, iterations=100, alpha=1.0, beta=2.0, evap=0.5, q=100):
    n = len(distances)
    pheromone = [[1.0]*n for _ in range(n)]
    best_route = None; best_cost = float("inf")
    for it in range(iterations):
        routes = []
        for _ in range(n_ants):
            visited = [0]; unvisited = set(range(1, n))
            while unvisited:
                cur = visited[-1]
                probs = []
                for j in unvisited:
                    tau = pheromone[cur][j] ** alpha
                    eta = (1.0 / max(distances[cur][j], 0.001)) ** beta
                    probs.append((j, tau * eta))
                total = sum(p for _, p in probs)
                r = random.random() * total; cum = 0
                chosen = probs[-1][0]
                for j, p in probs:
                    cum += p
                    if cum >= r: chosen = j; break
                visited.append(chosen); unvisited.remove(chosen)
            cost = sum(distances[visited[i]][visited[(i+1)%n]] for i in range(n))
            routes.append((visited, cost))
            if cost < best_cost: best_cost = cost; best_route = visited
        # Evaporate
        for i in range(n):
            for j in range(n): pheromone[i][j] *= (1 - evap)
        # Deposit
        for route, cost in routes:
            deposit = q / cost
            for i in range(n):
                a, b = route[i], route[(i+1)%n]
                pheromone[a][b] += deposit; pheromone[b][a] += deposit
        if it % (iterations//10) == 0: print(f"Iter {it}: best={best_cost:.2f}")
    return best_route, best_cost

def main():
    p = argparse.ArgumentParser(description="Ant Colony Optimization")
    p.add_argument("-n","--cities", type=int, default=15)
    p.add_argument("-i","--iters", type=int, default=100)
    p.add_argument("-s","--seed", type=int, default=42)
    a = p.parse_args()
    random.seed(a.seed)
    pts = [(random.uniform(0,100),random.uniform(0,100)) for _ in range(a.cities)]
    dist = [[math.sqrt((pts[i][0]-pts[j][0])**2+(pts[i][1]-pts[j][1])**2) for j in range(a.cities)] for i in range(a.cities)]
    route, cost = aco_tsp(dist, iterations=a.iters)
    print(f"\nBest tour cost: {cost:.2f}")

if __name__ == "__main__": main()
