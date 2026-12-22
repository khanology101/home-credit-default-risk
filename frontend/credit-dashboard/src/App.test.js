import { render, screen } from '@testing-library/react';
import App from './App';
import { ApplicantProvider } from './context/ApplicantContext';
import { getPortfolio, healthCheck } from './api';

jest.mock('./api', () => ({
  healthCheck     : jest.fn(),
  getPortfolio    : jest.fn(),
  scoreApplicant  : jest.fn(),
  explainApplicant: jest.fn(),
  askAgent        : jest.fn(),
}));

// CRA's resetMocks clears implementations before each test, so set them per test
beforeEach(() => {
  healthCheck.mockResolvedValue({ data: { status: 'ok' } });
});

const renderApp = () => render(<ApplicantProvider><App /></ApplicantProvider>);

test('renders navigation and the portfolio dashboard', async () => {
  const cap = (share, loans, ret) => ({
    per_loan_cap_share: share, loans_selected: loans, capital_deployed: 9_900_000, budget_used_share: 0.99,
    expected_annualised_return_effective: ret, avg_predicted_pd: 0.03, budget_binding: true, cap_binding: true,
  });
  getPortfolio.mockResolvedValue({ data: {  // synthetic summary in the API's shape
    published_cap: '5%', matches_deployed_model: true,
    assumptions: { candidates: 500, budget: 10_000_000, loan_rate_nominal_annual: 0.12, loan_rate_effective_annual: 0.1268 },
    caps: { '10%': cap(0.10, 20, 0.115), '5%': cap(0.05, 28, 0.1082), '2%': cap(0.02, 47, 0.081) },
    robustness: { samples: 50, expected_annualised_return_effective: { median: 0.108, p5: 0.105, p95: 0.112 } },
    backtest: { loan_selections: 1467, avg_predicted_pd: 0.0307, actual_default_rate: 0.0389, defaults: 57 },
  } });
  renderApp();
  expect(screen.getByRole('button', { name: /dashboard/i })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: /scorer/i })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: /ai agent/i })).toBeInTheDocument();
  expect(await screen.findByText('Portfolio Overview')).toBeInTheDocument();
  expect(screen.getByText('10.82%', { selector: 'p' })).toBeInTheDocument();
  expect(screen.getByText('5% (published)')).toBeInTheDocument();
  expect(screen.queryByText(/\$|risk-adj/i)).not.toBeInTheDocument();
});

test('shows a clear message, not NaN, when portfolio results are missing', async () => {
  getPortfolio.mockRejectedValue({ response: { status: 503, data: {
    detail: 'Portfolio results are not available on this deployment.' } } });
  renderApp();
  expect(await screen.findByText(/not available on this deployment/i)).toBeInTheDocument();
  expect(screen.getByText(/Live/)).toBeInTheDocument();   // API still shown as up
  expect(screen.queryByText(/NaN/)).not.toBeInTheDocument();
});
