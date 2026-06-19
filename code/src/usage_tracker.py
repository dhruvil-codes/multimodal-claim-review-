import threading

class UsageTracker:
    def __init__(self):
        self._lock = threading.Lock()
        self.reset()
        
    def reset(self):
        with self._lock:
            # Staged Strategy A
            self.stage_a_calls = 0
            self.stage_a_prompt_tokens = 0
            self.stage_a_completion_tokens = 0
            
            self.stage_c_calls = 0
            self.stage_c_prompt_tokens = 0
            self.stage_c_completion_tokens = 0
            
            # Baseline Strategy B
            self.strategy_b_calls = 0
            self.strategy_b_prompt_tokens = 0
            self.strategy_b_completion_tokens = 0
            
            self.cached_hits = 0

    def add_stage_a(self, prompt, completion):
        with self._lock:
            self.stage_a_calls += 1
            self.stage_a_prompt_tokens += prompt
            self.stage_a_completion_tokens += completion

    def add_stage_c(self, prompt, completion):
        with self._lock:
            self.stage_c_calls += 1
            self.stage_c_prompt_tokens += prompt
            self.stage_c_completion_tokens += completion

    def add_strategy_b(self, prompt, completion):
        with self._lock:
            self.strategy_b_calls += 1
            self.strategy_b_prompt_tokens += prompt
            self.strategy_b_completion_tokens += completion

    def add_cached_hit(self):
        with self._lock:
            self.cached_hits += 1

# Global tracker instance
tracker = UsageTracker()
