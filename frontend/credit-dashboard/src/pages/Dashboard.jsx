import { useEffect, useState } from 'react';
import { getPortfolio, healthCheck } from '../api';
import StatCard from '../components/StatCard';

const pct = (v, d = 2) => `${(v * 100).toFixed(d)}%`;
const units = v => `${(v / 1_000_000).toFixed(2)}M`;  // dataset currency units, unspecified

const BINDING = [
  ['budget_binding', 'budget'], ['cap_binding', 'per-loan cap'],
  ['min_loans_binding', 'minimum 20 loans'], ['pd_limit_binding', '35% PD limit'],
];

export default function Dashboard() {
  const [portfolio, setPortfolio] = useState(null);
  const [health,    setHealth]    = useState(null);
  const [loading,   setLoading]   = useState(true);
  const [portfolioError, setPortfolioError] = useState(null);

  useEffect(() => {
    // Independent requests: a missing portfolio must not mark the API as offline
    Promise.allSettled([getPortfolio(), healthCheck()])
      .then(([p, h]) => {
        if (p.status === 'fulfilled') setPortfolio(p.value.data);
        else setPortfolioError(p.reason?.response?.data?.detail || 'Portfolio results are unavailable.');
        if (h.status === 'fulfilled') setHealth(h.value.data);
      })
      .finally(() => setLoading(false));
  }, []);

  if (loading) return (
    <div className="flex items-center justify-center h-64 text-gray-400">
      Loading portfolio...
    </div>
  );

  const a   = portfolio?.assumptions;
  const pub = portfolio?.caps?.[portfolio?.published_cap];
  const rob = portfolio?.robustness?.expected_annualised_return_effective;
  const bt  = portfolio?.backtest;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-800">Portfolio Overview</h1>
        <p className="text-sm text-gray-400">
          API status:
          <span className={`ml-2 font-semibold ${health?.status === 'ok' ? 'text-green-500' : 'text-red-500'}`}>
            {health?.status === 'ok' ? '● Live' : '● Offline'}
          </span>
        </p>
      </div>

      {portfolioError || !pub ? (
        <div className="bg-yellow-50 border border-yellow-200 rounded-xl p-4 text-sm text-yellow-800">
          {portfolioError || 'Portfolio results are unavailable.'}
        </div>
      ) : (<>
      {!portfolio.matches_deployed_model && (
        <div className="bg-yellow-50 border border-yellow-200 rounded-xl p-3 text-xs text-yellow-800">
          These results were computed with a different model than the one being served.
        </div>
      )}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Loans Selected"
          value={pub.loans_selected}
          subtitle={`of ${a.candidates} candidates, cap ${portfolio.published_cap} per loan`}
          color="primary"
        />
        <StatCard
          title="Capital Deployed"
          value={units(pub.capital_deployed)}
          subtitle={`of ${units(a.budget)} budget (dataset currency units)`}
          color="success"
        />
        <StatCard
          title="Expected Annualised Return"
          value={pct(pub.expected_annualised_return_effective)}
          subtitle="Effective rate, before funding and operating costs"
          color="warning"
        />
        <StatCard
          title="Avg Predicted PD"
          value={pct(pub.avg_predicted_pd)}
          subtitle="Selected loans"
          color="danger"
        />
      </div>

      <div className="bg-white rounded-xl shadow p-6 space-y-3 text-sm text-gray-600">
        <h2 className="text-lg font-semibold text-gray-700">Per-loan cap comparison</h2>
        <table className="w-full text-left">
          <thead className="text-xs uppercase text-gray-400">
            <tr><th>Cap</th><th>Loans</th><th>Capital used</th><th>Expected annualised return</th><th>Binding</th></tr>
          </thead>
          <tbody>
            {Object.entries(portfolio.caps)
              .sort(([, x], [, y]) => y.per_loan_cap_share - x.per_loan_cap_share)
              .map(([cap, c]) => (
                <tr key={cap} className={`border-t ${cap === portfolio.published_cap ? 'font-semibold text-gray-800' : ''}`}>
                  <td className="py-1">{cap}{cap === portfolio.published_cap ? ' (published)' : ''}</td>
                  <td>{c.loans_selected}</td>
                  <td>{units(c.capital_deployed)} ({pct(c.budget_used_share, 0)})</td>
                  <td>{pct(c.expected_annualised_return_effective)}</td>
                  <td>{BINDING.filter(([k]) => c[k]).map(([, n]) => n).join(', ') || 'none'}</td>
                </tr>
              ))}
          </tbody>
        </table>
        <p>
          Loans are priced at {pct(a.loan_rate_nominal_annual, 0)} nominal
          = {pct(a.loan_rate_effective_annual)} effective. Over {portfolio.robustness.samples} other
          random candidate samples the expected annualised return ranged {pct(rob.p5)} to {pct(rob.p95)} (5th–95th
          percentile, median {pct(rob.median)}).
        </p>
        <p>
          Backtest: across {bt.distinct_loans.toLocaleString()} distinct selected loans, predicted
          default {pct(bt.avg_predicted_pd)}, actual {pct(bt.actual_default_rate)} ({bt.defaults} defaults).
        </p>
      </div>
      </>)}
    </div>
  );
}
