import wntr
import matplotlib.pyplot as plt
# 1. Load the EPANET network file
wn = wntr.network.WaterNetworkModel("data/Net3.inp")

# 2. Run the EPANET hydraulic simulation on Mac
sim = wntr.sim.EpanetSimulator(wn)
results = sim.run_sim()

# 3. Access node pressures and pipe flow rates as pandas DataFrames
pressures = results.node["pressure"]
flows = results.link["flowrate"]

print("Pressures (rows = time in seconds, cols = junctions):")
print(pressures.head())

print("\nPipe Flows (rows = time in seconds, cols = pipes):")
print(flows.head())


pressure_at_5hr = results.node["pressure"].loc[5 * 3600, :]
wntr.graphics.plot_network(wn, node_attribute=pressure_at_5hr, title="Pressure at Hour 5")
plt.show()