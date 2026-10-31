"""Markdown tables from eval.py JSON output. usage: fmt.py <result.json> [...]"""
import json, sys
TARGETS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
for p in sys.argv[1:]:
    o = json.load(open(p))
    print(f"\n<!-- {p} -->")
    if 'build_s' in o: print(f"build {o['build_s']:.0f}s, index {o['index_bytes']/1e6:.1f} MB")
    print('| nprobe | recall | cost/query | bytes_read | dist_bytes | ms/query (mean / max) | peak mem KB |')
    print('|---|---|---|---|---|---|---|')
    for r in o['rows']:
        print(f"| {r['knob']} | {r['recall']:.4f} | {r['cost']:.3g} | {r['bytes_read']:.3g} | {r['dist_bytes']:.3g} | {r['time_mean_ms']:.1f} / {r['time_max_ms']:.0f} | {r['peak_mem_kb']:.0f} |")
    print()
    print('| score (spec: mean 10·log10) | sum log10 | ' + ' | '.join(f'cost @{t}' for t in TARGETS) + ' |')
    print('|' + '---|' * (2 + len(TARGETS)))
    print(f"| {o['score']:.3f} | {o['score_sumlog10']:.3f} | " + ' | '.join(('**miss**' if c >= 7.1e9 else f'{c:.3g}') for c in o['per_target_cost']) + ' |')
