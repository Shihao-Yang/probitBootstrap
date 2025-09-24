#!/usr/bin/env python3
"""
Graceful keyboard interruption handler for simulation studies.

This module provides a reusable class for handling Ctrl+C interruptions
gracefully, automatically summarizing partial results and saving progress.
Use throughout the project like tqdm for consistent behavior.
"""

import signal
import sys
import time
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Callable, Optional
from tqdm import tqdm


class InterruptionHandler:
    """
    Handle keyboard interruptions gracefully during simulations.
    
    Features:
    - Automatic result summarization on Ctrl+C
    - Progress saving and restoration
    - Integration with tqdm progress bars
    - Customizable summary functions
    - Clean exit with partial results
    
    Usage:
        with InterruptionHandler(results, summary_func) as handler:
            for i in tqdm(range(n_sims)):
                result = run_simulation(i)
                handler.add_result(result)
                # Ctrl+C here will trigger automatic summary
    """
    
    def __init__(self, 
                 results_container: List[Dict[str, Any]], 
                 summary_function: Optional[Callable] = None,
                 save_path: Optional[str] = None,
                 min_results_for_summary: int = 1):
        """
        Initialize interruption handler.
        
        Parameters:
        -----------
        results_container : List[Dict]
            Container to store simulation results
        summary_function : Callable, optional
            Function to call for summarizing results on interruption
        save_path : str, optional
            Path to save partial results CSV
        min_results_for_summary : int
            Minimum number of results needed to trigger summary
        """
        self.results = results_container
        self.summary_func = summary_function or self._default_summary
        self.save_path = save_path
        self.min_results = min_results_for_summary
        self.original_handler = None
        self.interrupted = False
        self.start_time = None
        
    def __enter__(self):
        """Set up signal handler."""
        self.original_handler = signal.signal(signal.SIGINT, self._signal_handler)
        self.start_time = time.time()
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Restore original signal handler."""
        if self.original_handler is not None:
            signal.signal(signal.SIGINT, self.original_handler)
        
        # If we were interrupted, suppress the KeyboardInterrupt exception
        if self.interrupted:
            return True
        return False
    
    def add_result(self, result: Dict[str, Any]):
        """Add a simulation result to the container."""
        self.results.append(result)
    
    def _signal_handler(self, signum, frame):
        """Handle Ctrl+C interruption."""
        self.interrupted = True
        
        print("\n" + "="*60)
        print("🛑 KEYBOARD INTERRUPTION DETECTED")
        print("="*60)
        
        if len(self.results) >= self.min_results:
            print(f"📊 Summarizing {len(self.results)} partial results...")
            
            # Save partial results if path provided
            if self.save_path:
                try:
                    df = pd.DataFrame(self.results)
                    df.to_csv(self.save_path, index=False)
                    print(f"💾 Partial results saved: {self.save_path}")
                except Exception as e:
                    print(f"⚠️ Could not save partial results: {e}")
            
            # Run summary function
            try:
                self.summary_func(self.results)
            except Exception as e:
                print(f"⚠️ Summary function failed: {e}")
                self._default_summary(self.results)
                
        else:
            print(f"⚠️ Only {len(self.results)} results available (minimum {self.min_results} needed for summary)")
        
        # Show timing info
        if self.start_time:
            elapsed = time.time() - self.start_time
            print(f"⏱️ Elapsed time: {elapsed:.1f}s")
        
        print("\n✅ Graceful exit completed")
        print("="*60)
        
        # Exit gracefully
        sys.exit(0)
    
    def _default_summary(self, results: List[Dict[str, Any]]):
        """Default summary function if none provided."""
        if not results:
            print("No results to summarize")
            return
            
        df = pd.DataFrame(results)
        
        print(f"\nDEFAULT SUMMARY ({len(df)} results):")
        print("-" * 40)
        
        # Show basic statistics for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            print("NUMERIC COLUMNS:")
            for col in numeric_cols[:10]:  # Limit to first 10 columns
                values = df[col].dropna()
                if len(values) > 0:
                    print(f"  {col}: {values.mean():.4f} ± {values.std():.4f} (n={len(values)})")
        
        # Show categorical summaries
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(categorical_cols) > 0:
            print("\nCATEGORICAL COLUMNS:")
            for col in categorical_cols[:5]:  # Limit to first 5 columns
                counts = df[col].value_counts()
                print(f"  {col}: {dict(counts.head(3))}")


class SimulationRunner:
    """
    Enhanced simulation runner with built-in interruption handling.
    
    Usage:
        runner = SimulationRunner(
            simulation_func=my_simulation,
            summary_func=my_summary,
            save_path="results/partial_results.csv"
        )
        results = runner.run(n_simulations=100, **sim_kwargs)
    """
    
    def __init__(self, 
                 simulation_function: Callable,
                 summary_function: Optional[Callable] = None,
                 save_path: Optional[str] = None,
                 progress_desc: str = "Simulations"):
        """
        Initialize simulation runner.
        
        Parameters:
        -----------
        simulation_function : Callable
            Function that takes (sim_index, **kwargs) and returns Dict result
        summary_function : Callable, optional
            Function for result analysis/visualization
        save_path : str, optional
            Path to save results
        progress_desc : str
            Description for progress bar
        """
        self.simulation_func = simulation_function
        self.summary_func = summary_function
        self.save_path = save_path
        self.progress_desc = progress_desc
        
    def run(self, n_simulations: int, **kwargs) -> List[Dict[str, Any]]:
        """
        Run simulations with interruption handling.
        
        Parameters:
        -----------
        n_simulations : int
            Number of simulations to run
        **kwargs : 
            Additional arguments passed to simulation function
            
        Returns:
        --------
        List[Dict] : Simulation results
        """
        results = []
        
        with InterruptionHandler(
            results, 
            self.summary_func, 
            self.save_path
        ) as handler:
            
            pbar = tqdm(range(n_simulations), desc=self.progress_desc)
            
            for sim_idx in pbar:
                try:
                    result = self.simulation_func(sim_idx, **kwargs)
                    handler.add_result(result)
                    
                    # Update progress bar with summary info
                    if len(results) > 0:
                        pbar.set_postfix({
                            'Success': len(results),
                            'Latest': sim_idx + 1
                        })
                        
                except Exception as e:
                    if sim_idx < 3:  # Only show first few errors
                        tqdm.write(f"⚠️ Simulation {sim_idx+1} failed: {e}")
                    continue
            
            pbar.close()
        
        return results


def with_interruption_handler(summary_func: Optional[Callable] = None, 
                            save_path: Optional[str] = None):
    """
    Decorator for adding interruption handling to functions.
    
    Usage:
        @with_interruption_handler(summary_func=analyze_results)
        def my_experiment():
            results = []
            # ... run simulations ...
            return results
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            results = []
            
            with InterruptionHandler(results, summary_func, save_path):
                return func(*args, **kwargs)
                
        return wrapper
    return decorator


if __name__ == "__main__":
    # Example usage
    import random
    
    def example_simulation(sim_idx, param=1.0):
        """Example simulation function."""
        time.sleep(0.1)  # Simulate work
        return {
            'simulation': sim_idx,
            'parameter': param,
            'result': random.gauss(param, 0.1),
            'success': random.random() > 0.1
        }
    
    def example_summary(results):
        """Example summary function."""
        df = pd.DataFrame(results)
        print(f"\nEXAMPLE ANALYSIS ({len(df)} results):")
        print(f"Mean result: {df['result'].mean():.4f}")
        print(f"Success rate: {df['success'].mean():.1%}")
    
    print("🧪 Testing InterruptionHandler...")
    print("Press Ctrl+C during execution to test interruption handling")
    
    runner = SimulationRunner(
        simulation_function=example_simulation,
        summary_function=example_summary,
        save_path="test_interruption_results.csv",
        progress_desc="Test Sims"
    )
    
    results = runner.run(n_simulations=50, param=2.5)
    
    if results:
        print(f"\n✅ Completed {len(results)} simulations normally")
    else:
        print("\n🛑 Execution was interrupted")