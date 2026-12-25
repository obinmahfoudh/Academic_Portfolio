import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# 1. LOAD DATA
# SNAP Bitcoin OTC format: SOURCE, TARGET, RATING, TIME
cols = ['source', 'target', 'rating', 'time']
df = pd.read_csv('network.csv', names=cols)

# Convert Unix time to readable datetime for temporal analysis
df['datetime'] = pd.to_datetime(df['time'], unit='s')
df['month_year'] = df['datetime'].dt.to_period('M')

# Create the full Directed Graph
G = nx.from_pandas_edgelist(df, 'source', 'target', edge_attr='rating', create_using=nx.DiGraph())

print(f"Network Loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# ---------------------------------------------------------
# 2. INITIAL ANALYSIS (Degree Distribution)
# ---------------------------------------------------------
def plot_degree_dist(G):
    in_degrees = [d for n, d in G.in_degree()]
    out_degrees = [d for n, d in G.out_degree()]
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(in_degrees, bins=50, color='skyblue', log=True)
    plt.title("In-Degree Distribution (Log Scale)")
    plt.xlabel("Number of Ratings Received")
    
    plt.subplot(1, 2, 2)
    plt.hist(out_degrees, bins=50, color='salmon', log=True)
    plt.title("Out-Degree Distribution (Log Scale)")
    plt.xlabel("Number of Ratings Given")
    
    plt.tight_layout()
    plt.show()

plot_degree_dist(G)

# ---------------------------------------------------------
# 3. CENTRALITY (On Positive Subgraph)
# ---------------------------------------------------------
# Standard centrality metrics struggle with negative weights, 
# so we analyze the "Trust" structure using only positive edges.
G_pos = nx.DiGraph([(u, v, d) for u, v, d in G.edges(data=True) if d['rating'] > 0])

# Eigenvector Centrality
# The standard version is more stable for disconnected graphs
# It might take a bit longer to run on large graphs
eig_cent = nx.eigenvector_centrality(G, weight='rating', max_iter=1000)

# Katz Centrality (Using a small alpha to ensure convergence)
phi = max(nx.adjacency_spectrum(G).real)
alpha = 1/phi * 0.85 # Safety margin for convergence
katz_cent = nx.katz_centrality_numpy(G, alpha=alpha, weight='rating')

print("Top 3 Nodes by Eigenvector Centrality:", sorted(eig_cent.items(), key=lambda x: x[1], reverse=True)[:5])

print("Top 3 Nodes by Katz Centrality:", sorted(katz_cent.items(), key=lambda x: x[1], reverse=True)[:5])

# ---------------------------------------------------------
# 4. FAIRNESS AND GOODNESS (F&G) ALGORITHM
# ---------------------------------------------------------
def compute_fairness_goodness_v2(G, iterations=100):
    print("Computing fairness goodness...")
    nodes = G.nodes()
    fairness = {node: 1.0 for node in nodes}
    goodness = {node: 1.0 for node in nodes} # Starting at 1.0 matches the paper
    
    # We need these to compare the 'previous' total to the 'current' total
    prev_total_f = 0
    prev_total_g = 0
    
    threshold = 0.001 

    for i in range(iterations):
        current_total_f = 0
        current_total_g = 0
        
        # 1. Update Goodness
        new_goodness = {}
        for node in nodes:
            in_edges = G.in_edges(node, data=True)
            if in_edges:
                g_sum = sum(fairness[u] * (d['rating'] / 10.0) for u, v, d in in_edges)
                new_goodness[node] = g_sum / len(in_edges)
            else:
                new_goodness[node] = 0
            current_total_g += new_goodness[node]
        goodness = new_goodness

        # 2. Update Fairness
        new_fairness = {}
        for node in nodes:
            out_edges = G.out_edges(node, data=True)
            if out_edges:
                f_sum = sum(abs(d['rating'] - (goodness[v] * 10)) / 20.0 for u, v, d in out_edges)
                new_fairness[node] = 1.0 - (f_sum / len(out_edges))
            else:
                new_fairness[node] = 1.0
            current_total_f += new_fairness[node]
        
        # 3. Calculate Differences
        # We use 'i > 0' because we can't have a difference on the very first try
        if i > 0:
            diff_f = abs(current_total_f - prev_total_f)
            diff_g = abs(current_total_g - prev_total_g)
            
            print(f"Iteration {i} | Diff F: {diff_f:.6f} | Diff G: {diff_g:.6f}")
            
            # The 'AND' ensures both scores have stabilized
            if diff_f < threshold and diff_g < threshold:
                print(f"Converged at iteration {i}")
                break
        
        # 4. Critical Step: Update the 'previous' values for the NEXT loop
        fairness = new_fairness
        prev_total_f = current_total_f
        prev_total_g = current_total_g

    return fairness, goodness

fairness, goodness = compute_fairness_goodness_v2(G)

# Convert your fairness and goodness dictionaries to lists
f_vals = list(fairness.values())
g_vals = list(goodness.values())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 1. Fairness Distribution (The Consistency of Raters)
ax1.hist(f_vals, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
ax1.set_title('Distribution of Fairness Scores', fontweight='bold', fontsize=14)
ax1.set_xlabel('Fairness (0 = Inconsistent, 1 = High Consensus)')
ax1.set_ylabel('Number of Users (Log Scale)')
ax1.set_yscale('log') # Essential to see the outliers
ax1.grid(axis='y', alpha=0.3)

# 2. Goodness Distribution (The Reputation of Traders)
ax2.hist(g_vals, bins=30, color='salmon', edgecolor='black', alpha=0.7)
ax2.set_title('Distribution of Goodness Scores', fontweight='bold', fontsize=14)
ax2.set_xlabel('Goodness (-1 = Scammer, 1 = Trusted Trader)')
ax2.set_ylabel('Number of Users (Log Scale)')
ax2.set_yscale('log')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()

import matplotlib.patches as mpatches

# 1. EXTRACT THE MAIN COMPONENT FOR BETTER VISUALS
# Visualizing 6,000 nodes is messy; we'll focus on the core traders
largest_cc = max(nx.weakly_connected_components(G), key=len)
G_core = G.subgraph(largest_cc).copy()

# 2. CALCULATE TRIANGLES
# NetworkX 'triangles' function only works on undirected graphs
G_undirected = G_core.to_undirected()
tri_dict = nx.triangles(G_undirected)
total_triangles = sum(tri_dict.values()) // 3
avg_clustering = nx.average_clustering(G_undirected)

print(f"Total Triangles in Core: {total_triangles}")
print(f"Average Clustering Coefficient: {avg_clustering:.4f}")

# Assuming 'G' is your total network and 'G_core' is the filtered version
total_nodes = G.number_of_nodes()
core_nodes = G_core.number_of_nodes()
core_percentage = (core_nodes / total_nodes) * 100

print(f"--- Network Size Analysis ---")
print(f"Total Nodes in Dataset: {total_nodes}")
print(f"Nodes in the 'Core' (Main Component): {core_nodes}")
print(f"Market Integration: {core_percentage:.2f}% of users are part of the main trading hub.")

wcc_size = len(max(nx.weakly_connected_components(G), key=len))
scc_size = len(max(nx.strongly_connected_components(G), key=len))

print(f"Total Market Participants (WCC): {wcc_size}")
print(f"Core Reciprocal Traders (SCC): {scc_size}")

# Optional: Count how many 'Islands' exist outside the core
num_components = nx.number_weakly_connected_components(G)
print(f"Number of isolated 'Islands': {num_components - 1}")

num_components = nx.number_strongly_connected_components(G)
print(f"Number of isolated 'Islands': {num_components - 1}")


# Create a DataFrame of degrees
degree_df = pd.DataFrame({
    'node': [n for n, d in G.nodes(data=True)],
    'in_degree': [G.in_degree(n) for n in G.nodes()],
    'out_degree': [G.out_degree(n) for n in G.nodes()]
})

# Filter for 'Hubs' (e.g., more than 50 ratings received)
hubs = degree_df[degree_df['in_degree'] > 50].copy()

# Calculate the 'Reciprocity Ratio' (Out / In)
# A low ratio means they are a 'Passive Hub'
hubs['ratio'] = hubs['out_degree'] / hubs['in_degree']

passive_hubs = hubs.sort_values('ratio').head(5)

print("--- Top 5 Passive Hubs (The 'Service Providers') ---")
print(passive_hubs[['node', 'in_degree', 'out_degree', 'ratio']])

# 3. SET UP VISUAL ATTRIBUTES
# Node size based on In-Degree (Fame)
d = dict(G_core.in_degree())
node_sizes = [v * 5 for v in d.values()]

# Node color based on Goodness (from your previous F&G calculation)
# We'll map Goodness to a Red-Yellow-Green scale
node_colors = [goodness.get(n, 0) for n in G_core.nodes()]

# 4. DRAWING
plt.figure(figsize=(15, 12))
pos = nx.spring_layout(G_core, k=0.15, iterations=50, seed=42)

# Draw edges with low alpha so they don't overwhelm the nodes
nx.draw_networkx_edges(G_core, pos, alpha=0.05, edge_color='gray', arrows=False)

# Draw nodes
nodes = nx.draw_networkx_nodes(G_core, pos, 
                               node_size=node_sizes, 
                               node_color=node_colors, 
                               cmap=plt.cm.RdYlGn, 
                               alpha=0.8)

plt.colorbar(nodes, label='Goodness Score (Reputation)')
plt.title(f"Bitcoin OTC Trust Network\nTriangles: {total_triangles} | Clustering: {avg_clustering:.4f}")
plt.axis('off')

# Add a legend for clarity
red_patch = mpatches.Patch(color='red', label='Low Goodness (Potential Scammer)')
green_patch = mpatches.Patch(color='green', label='High Goodness (Trusted)')
plt.legend(handles=[red_patch, green_patch], loc='lower left')

plt.show()

# ---------------------------------------------------------
# 5. TEMPORAL ANALYSIS
# ---------------------------------------------------------
timeline = []
months = sorted(df['month_year'].unique())

for month in months:
    # Filter data up to this month (Cumulative Growth)
    monthly_df = df[df['month_year'] <= month]
    G_month = nx.from_pandas_edgelist(monthly_df, 'source', 'target', edge_attr='rating', create_using=nx.DiGraph())
    #print(f"Month {df['month_year']}")
    f, g = compute_fairness_goodness_v2(G_month, iterations=5)
    avg_f = np.mean(list(f.values()))
    avg_g = np.mean(list(g.values()))
    
    timeline.append({'month': str(month), 'avg_fairness': avg_f, 'avg_goodness': avg_g})

time_df = pd.DataFrame(timeline)

# Plot Temporal Change
plt.figure(figsize=(10, 5))
plt.plot(time_df['month'], time_df['avg_fairness'], label='Average Network Fairness', marker='o')
plt.xticks(rotation=45)
plt.title("Network Reliability (Fairness) Over Time")
plt.legend()
plt.grid(True)
plt.show()

# Plot Temporal Change
plt.figure(figsize=(10, 5))
# plt.plot(time_df['month'], time_df['avg_fairness'], label='Average Network Fairness', marker='o')
plt.xticks(rotation=45)
plt.title("Network Reliability (Goodness) Over Time")
plt.legend()
plt.grid(True)
plt.plot(time_df['month'], time_df['avg_goodness'], label = 'Average Network Goodness', marker= 'o')
plt.show()

# 1. IDENTITY PLOT (In-Degree vs. Sum of Weights)
# ---------------------------------------------------------
in_degree_map = df.groupby('target')['rating'].count()
out_degree_map = df.groupby('source')['rating'].count()
sum_weights_map = df.groupby('target')['rating'].sum()

plt.figure(figsize=(10, 6))
plt.scatter(in_degree_map, sum_weights_map, alpha=0.5, c='darkblue', s=10)
plt.axhline(0, color='red', linestyle='--')
plt.title("Volume vs. Reputation")
plt.xlabel("Total Ratings Received (In-Degree)")
plt.ylabel("Cumulative Reputation (Sum of Weights)")
plt.text(max(in_degree_map)*0.7, max(sum_weights_map)*0.8, "Trusted", color='green', fontweight='bold')
plt.text(max(in_degree_map)*0.7, min(sum_weights_map)*0.8, "Not Trusted", color='red', fontweight='bold')
plt.grid(True, alpha=0.3)
plt.show()

# 2. BIVARIATE PLOT (Positive vs. Negative In-Degree)
# ---------------------------------------------------------
pos_in = df[df['rating'] > 0].groupby('target')['rating'].count()
neg_in = df[df['rating'] < 0].groupby('target')['rating'].count()

# Merge to ensure alignment
bivariate = pd.DataFrame({'pos': pos_in, 'neg': neg_in}).fillna(0)

plt.figure(figsize=(12, 7))

# s=50 makes points bigger; edgecolors='black' makes them pop
# cmap='Reds' or 'viridis' provides higher contrast
scatter = plt.scatter(bivariate['pos'], bivariate['neg'], 
            alpha=0.7, 
            s=40, 
            c=bivariate['neg'], 
            cmap='Reds', 
            edgecolors='none')

plt.title("Saints, Scammers, and Controversial Figures", fontsize=15, fontweight='bold')
plt.xlabel("Number of Positive Ratings (Trust)", fontsize=12)
plt.ylabel("Number of Negative Ratings (Distrust)", fontsize=12)

# Set logarithmic scales to see the distribution better
#plt.xscale('log')
#plt.yscale('log')

plt.grid(True, which="both", ls="-", alpha=0.3)
plt.colorbar(scatter, label='Intensity of Negative Ratings')

# Better Annotation Placement
plt.annotate('Trusted Users(High Trust, No Scams)', xy=(bivariate['pos'].max(), 1), 
             xytext=(bivariate['pos'].max()*0.2, 0.8), color='darkgreen', weight='bold',
             arrowprops=dict(arrowstyle="->", color='green'))

plt.annotate('Scammers\n(Pure Negative)', xy=(1, bivariate['neg'].max()), 
             xytext=(2, bivariate['neg'].max()*0.5), color='darkred', weight='bold',
             arrowprops=dict(arrowstyle="->", color='red'))

plt.annotate('Mixed\n(Mixed Reputation)', xy=(bivariate['pos'].median(), bivariate['neg'].median()), 
             xytext=(10, 10), color='orange', weight='bold')

plt.tight_layout()
plt.show()

# 3. BALANCED VS UNBALANCED TRIANGLES
# ---------------------------------------------------------
# We look for A->B, B->C, A->C and check the product of signs
# Balanced: +++, +--, Unbalanced: ++-, ---
G = nx.from_pandas_edgelist(df, 'source', 'target', edge_attr='rating', create_using=nx.DiGraph())

def analyze_triangles(G):
    balanced = 0
    unbalanced = 0
    # Simplification: treat as undirected for triad identification
    undirected = G.to_undirected()
    for node in G.nodes():
        neighbors = list(undirected.neighbors(node))
        for i in range(len(neighbors)):
            for j in range(i + 1, len(neighbors)):
                if undirected.has_edge(neighbors[i], neighbors[j]):
                    # Get signs of edges
                    s1 = 1 if G.get_edge_data(node, neighbors[i], {'rating':0})['rating'] > 0 else -1
                    s2 = 1 if G.get_edge_data(neighbors[i], neighbors[j], {'rating':0})['rating'] > 0 else -1
                    s3 = 1 if G.get_edge_data(node, neighbors[j], {'rating':0})['rating'] > 0 else -1
                    if s1 * s2 * s3 > 0: balanced += 1
                    else: unbalanced += 1
    return balanced // 3, unbalanced // 3 # Divide by 3 as each triangle is counted thrice

b, u = analyze_triangles(G)
plt.figure(figsize=(6, 6))
plt.bar(['Balanced', 'Unbalanced'], [b, u], color=['green', 'red'])
plt.title("Structural Balance in the Network")
plt.ylabel("Count of Triangles")
plt.show()

# 4. CLUSTERING OVER TIME
# ---------------------------------------------------------
timeline_clustering = []
months = sorted(df['month_year'].unique())
for month in months:
    temp_df = df[df['month_year'] <= month]
    temp_G = nx.from_pandas_edgelist(temp_df, 'source', 'target').to_undirected()
    timeline_clustering.append(nx.average_clustering(temp_G))

plt.figure(figsize=(10, 5))
plt.plot([str(m) for m in months], timeline_clustering, marker='o', color='purple')
plt.xticks(rotation=45)
plt.title("Network Density (Clustering) Over Time")
plt.ylabel("Avg. Clustering Coefficient")
plt.show()

# 5. THE SCAMMER'S LIFECYCLE (Example Node)
# ---------------------------------------------------------
# Find a node that has at least one -10 rating late in the data
scam_target = df[df['rating'] == -10].iloc[-1]['target']
scam_history = []

for month in months:
    temp_df = df[df['month_year'] <= month]
    G_t = nx.from_pandas_edgelist(temp_df, 'source', 'target', edge_attr='rating', create_using=nx.DiGraph())
    # Re-use your compute_fairness_goodness function here
    # (Assuming it's defined in your script)
    f, g = compute_fairness_goodness_v2(G_t, iterations=5) 
    scam_history.append(g.get(scam_target, 0))

plt.figure(figsize=(10, 5))
plt.plot([str(m) for m in months], scam_history, color='red', linewidth=2)
plt.axhline(0, color='black', linewidth=0.5)
plt.title(f"The 'Long Con' Lifecycle: Goodness of Node {scam_target}")
plt.ylabel("Goodness Score")
plt.xlabel("Timeline")
plt.show()

# 1. FIND THE FIRST APPEARANCE OF EACH NODE
# Combine source and target to find when a node ID first entered the system
first_src = df.groupby('source')['time'].min()
first_tgt = df.groupby('target')['time'].min()

# Merge them and find the overall minimum time for each node
first_seen = pd.concat([first_src, first_tgt]).groupby(level=0).min()
first_seen_df = pd.DataFrame({'node': first_seen.index, 'time': first_seen.values})
first_seen_df['datetime'] = pd.to_datetime(first_seen_df['time'], unit='s')

# 2. GROUP BY MONTH AND CALCULATE CUMULATIVE SUM
first_seen_df['month_year'] = first_seen_df['datetime'].dt.to_period('M')
monthly_new_users = first_seen_df.groupby('month_year').size()
cumulative_users = monthly_new_users.cumsum()

# 3. PLOT THE ADOPTION CURVE
plt.figure(figsize=(12, 6))
cumulative_users.plot(kind='line', marker='o', color='darkorange', linewidth=2)
plt.title("Bitcoin OTC Adoption Curve: Cumulative Unique Users (2010-2016)")
plt.ylabel("Total Number of Unique Node IDs")
plt.xlabel("Timeline")
plt.grid(True, alpha=0.3)

# Highlight the 2011 "Viral Spike"
# plt.annotate('2011 Viral Expansion', xy=('2011-06', cumulative_users['2011-06']), 
#             xytext=('2010-12', 4000), arrowprops=dict(facecolor='black', shrink=0.05))

plt.show()