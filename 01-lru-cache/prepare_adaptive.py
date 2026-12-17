from pathlib import Path
import re

root = Path(__file__).resolve().parent
source = root / 'include/FullyRecycledLRUCache.hpp'
target = root / 'include/AdaptiveHashCache.hpp'
if not source.is_file():
    raise SystemExit(f'Missing {source}; run this in your existing 01-lru-cache project.')
if target.exists():
    raise SystemExit(f'{target} already exists; remove it only if you want to regenerate it.')
code = source.read_text()
code = re.sub(r'\bFullyRecycledLRUCache\b', 'AdaptiveHashCache', code)
if 'private:' not in code or 'class AdaptiveHashCache' not in code:
    raise SystemExit('Unexpected V5 header format. No changes made.')
method = '''    // Export least-recent to most-recent without changing recency or statistics.
    std::vector<std::pair<int, int>> snapshot() const {
        std::vector<std::pair<int, int>> result;
        result.reserve(cache.size());
        for (const Node* node = tail; node != nullptr; node = node->prev) {
            result.emplace_back(node->key, node->value);
        }
        return result;
    }

'''
code = code.replace('private:', method + 'private:', 1)
code = '#include <vector>\n#include <utility>\n' + code
target.write_text(code)
print(f'Created {target.relative_to(root)}; V5 is unchanged.')
