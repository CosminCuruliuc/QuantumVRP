import matplotlib.pyplot as plt
import numpy as np
import json

def calculate_variable_counts(case_data, params):
    import math

    HOURS_PER_DAY = 24.0
    B_SLACK_DEADLINE_FIXED = 3

    orders_list = case_data.get('client_orders', [])
    providers_list = case_data.get('transport_providers', [])
    locations = set(case_data.get("locations", []))
    num_locations = len(locations)
    num_vehicles = len(providers_list)
    num_orders = len(orders_list)

    orders = {o['no']: {'deadline_hours': float(o.get('delivery_interval_days', 99)) * HOURS_PER_DAY} for o in
              orders_list}
    vehicles = {p['no']: {'cap_weight': float(p.get('weight_capacity_t', 0))} for p in providers_list}

    rho = params.get('rho', 1.0)

    max_deadline = max((o.get('deadline_hours', 0.0) for o in orders.values()), default=0.0)
    max_T_estimate = max_deadline + HOURS_PER_DAY * 2
    B_T = math.ceil(math.log2(max_T_estimate + 1)) if max_T_estimate > 0 else 1

    max_cap = max((v.get('cap_weight', 0.0) for v in vehicles.values()), default=0.0)
    B_L = math.ceil(math.log2(max_cap + 1)) if max_cap > 0 else 1

    B_SLACK_DEADLINE = B_SLACK_DEADLINE_FIXED

    bits_needed_cap_slack = {}
    for k, vehicle in vehicles.items():
        scaled_cap = math.floor(vehicle['cap_weight'] / rho)
        bits_needed = max(1, math.ceil(math.log2(scaled_cap + 1))) if scaled_cap > 0 else 1
        bits_needed_cap_slack[k] = bits_needed

    count_x = num_vehicles * num_locations * (num_locations - 1)
    count_t = num_locations * B_T
    count_lw = num_vehicles * num_locations * B_L
    count_slack_d = num_orders * B_SLACK_DEADLINE
    count_slack_c = sum(bits_needed_cap_slack.values()) * num_locations

    return {
        "Routing (x_idx)": count_x,
        "Time (t_idx)": count_t,
        "Load (lw_idx)": count_lw,
        "Deadline slack (slack_d_idx)": count_slack_d,
        "Capacity slack (slack_c_idx)": count_slack_c
    }

json_string = """
{
  "driving_distances_km": {
    "Piatra Neamt (PN)": { "Bacau (BC)": 61.3, "Suceava (SV)": 103.0, "Botosani (BT)": 121.7, "Iasi (IS)": 130.3, "Vaslui (VS)": 131.1 },
    "Bacau (BC)": { "Piatra Neamt (PN)": 61.3, "Suceava (SV)": 146.7, "Botosani (BT)": 148.4, "Iasi (IS)": 114.3, "Vaslui (VS)": 87.4 },
    "Suceava (SV)": { "Piatra Neamt (PN)": 103.0, "Bacau (BC)": 146.7, "Botosani (BT)": 35.1, "Iasi (IS)": 136.9, "Vaslui (VS)": 188.7 },
    "Botosani (BT)": { "Piatra Neamt (PN)": 121.7, "Bacau (BC)": 148.4, "Suceava (SV)": 35.1, "Iasi (IS)": 108.4, "Vaslui (VS)": 173.7 },
    "Iasi (IS)": { "Piatra Neamt (PN)": 130.3, "Bacau (BC)": 114.3, "Suceava (SV)": 136.9, "Botosani (BT)": 108.4, "Vaslui (VS)": 68.5 },
    "Vaslui (VS)": { "Piatra Neamt (PN)": 131.1, "Bacau (BC)": 87.4, "Suceava (SV)": 188.7, "Botosani (BT)": 173.7, "Iasi (IS)": 68.5 }
  },
  "locations_coordinates": {},
  "case_studies": [
    { "name": "Realistic Heterogeneous", "locations": ["Piatra Neamt (PN)", "Bacau (BC)", "Suceava (SV)", "Botosani (BT)", "Iasi (IS)", "Vaslui (VS)"], "client_orders": [{"no": 1, "delivery_interval_days": 1}, {"no": 2, "delivery_interval_days": 1}, {"no": 3, "delivery_interval_days": 2}, {"no": 4, "delivery_interval_days": 2}, {"no": 5, "delivery_interval_days": 1}, {"no": 6, "delivery_interval_days": 2}], "transport_providers": [{"no": 1, "weight_capacity_t": 24.0}, {"no": 2, "weight_capacity_t": 1.5}, {"no": 3, "weight_capacity_t": 3.5}]},
    { "name": "Simple Verifiable", "locations": ["Vaslui (VS)", "Iasi (IS)", "Bacau (BC)", "Piatra Neamt (PN)"], "client_orders": [{"no": 201, "delivery_interval_days": 1}, {"no": 202, "delivery_interval_days": 1}], "transport_providers": [{"no": 101, "weight_capacity_t": 6.0}, {"no": 102, "weight_capacity_t": 4.0}]},
    { "name": "Infeasible - Capacity", "locations": ["Vaslui (VS)", "Bacau (BC)", "Piatra Neamt (PN)"], "client_orders": [{"no": 301, "delivery_interval_days": 1}], "transport_providers": [{"no": 201, "weight_capacity_t": 10.0}]},
    { "name": "Medium Complexity", "locations": ["Vaslui (VS)", "Iasi (IS)", "Bacau (BC)", "Piatra Neamt (PN)", "Botosani (BT)"], "client_orders": [{"no": 401, "delivery_interval_days": 1}, {"no": 402, "delivery_interval_days": 2}, {"no": 403, "delivery_interval_days": 2}, {"no": 404, "delivery_interval_days": 2}], "transport_providers": [{"no": 301, "weight_capacity_t": 10.0}, {"no": 302, "weight_capacity_t": 8.0}, {"no": 303, "weight_capacity_t": 5.0}]},
    { "name": "Larger Complexity", "locations": ["Piatra Neamt (PN)", "Bacau (BC)", "Suceava (SV)", "Botosani (BT)", "Iasi (IS)", "Vaslui (VS)"], "client_orders": [{"no": 501, "delivery_interval_days": 1}, {"no": 502, "delivery_interval_days": 1}, {"no": 503, "delivery_interval_days": 2}, {"no": 504, "delivery_interval_days": 2}, {"no": 505, "delivery_interval_days": 1}, {"no": 506, "delivery_interval_days": 2}, {"no": 507, "delivery_interval_days": 1}, {"no": 508, "delivery_interval_days": 1}, {"no": 509, "delivery_interval_days": 2}, {"no": 510, "delivery_interval_days": 2}], "transport_providers": [{"no": 401, "weight_capacity_t": 24.0}, {"no": 402, "weight_capacity_t": 10.0}, {"no": 403, "weight_capacity_t": 10.0}, {"no": 404, "weight_capacity_t": 15.0}, {"no": 405, "weight_capacity_t": 5.0}]}
  ]
}
"""
full_dataset = json.loads(json_string)

QUBO_PARAMS = {'rho': 10.0}
rho_value = QUBO_PARAMS['rho']  # use this both in title and filename

data = {}
case_names = []
for case in full_dataset['case_studies']:
    case_names.append(case['name'])
    counts = calculate_variable_counts(case, QUBO_PARAMS)
    data[case['name']] = list(counts.values())

labels = list(counts.keys())
values_by_cat = {label: [data[case_name][i] for case_name in case_names] for i, label in enumerate(labels)}

fig, ax = plt.subplots(figsize=(14, 9))
bar_width = 0.6
indices = np.arange(len(case_names))
colors = ['#4c72b0', '#55a868', '#c44e52', '#8172b2', '#f59542']
bottom = np.zeros(len(case_names))

for i, (category, values) in enumerate(values_by_cat.items()):
    ax.bar(indices, values, bar_width, label=category, color=colors[i], bottom=bottom)
    bottom += np.array(values)

ax.set_ylabel('Number of QUBO variables', fontsize=12)
ax.set_xlabel('Case study', fontsize=12)
ax.set_title(
    f'Contribution of constraints to the number of variables in the QUBO matrix (rho = {rho_value})',
    fontsize=14,
    pad=20
)
ax.set_xticks(indices)
ax.set_xticklabels(case_names, rotation=25, ha="right")
ax.legend(title='Variable type')

ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=.25)
ax.set_axisbelow(True)

totals = bottom
for i, total in enumerate(totals):
    ax.text(i, total + 5, str(int(total)), ha='center', fontweight='bold')

plt.ylim(top=max(totals) * 1.1)
plt.tight_layout()

# export figure as image, including rho value in the filename
output_filename = f"qubo_variables_rho_{rho_value}.png"
plt.savefig(output_filename, dpi=300, bbox_inches='tight')

plt.show()
print(f"Figure saved as: {output_filename}")
