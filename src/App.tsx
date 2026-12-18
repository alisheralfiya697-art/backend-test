/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

export default function App() {
  return (
    <main className="min-h-screen bg-slate-50 text-slate-900 flex items-center justify-center p-6">
      <div className="max-w-xl w-full bg-white border border-slate-200 rounded-xl p-8 shadow-sm space-y-4">
        <h1 className="text-xl font-semibold text-slate-900">
          Backtesting Intern Assessment (`backtest_alfiya`)
        </h1>
        <p className="text-sm text-slate-600">
          The Python CLI backtesting project is packaged in{' '}
          <code className="bg-slate-100 px-1.5 py-0.5 rounded">backtest_alfiya/</code> and{' '}
          <code className="bg-slate-100 px-1.5 py-0.5 rounded">backtest_alfiya.zip</code>.
        </p>
        <div className="bg-slate-900 text-slate-100 text-xs font-mono p-4 rounded-lg overflow-x-auto">
          python main.py --input prices.csv --output output --fast 20 --slow 50 --capital 100000 --cost 0.001
        </div>
      </div>
    </main>
  );
}
