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
  getPortfolio.mockResolvedValue({ data: {
    loans_approved: 20, loans_rejected: 480, capital_deployed: 9999585,
    avg_default_prob: 0.0232, total_risk_adj_return: 3183866, return_on_capital: 0.3184,
  } });
  renderApp();
  expect(screen.getByRole('button', { name: /dashboard/i })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: /scorer/i })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: /ai agent/i })).toBeInTheDocument();
  expect(await screen.findByText('Portfolio Overview')).toBeInTheDocument();
  expect(screen.getByText('31.84%', { selector: 'p' })).toBeInTheDocument();
});

test('shows a clear message, not NaN, when portfolio results are missing', async () => {
  getPortfolio.mockRejectedValue({ response: { status: 503, data: {
    detail: 'Portfolio results are not available on this deployment.' } } });
  renderApp();
  expect(await screen.findByText(/not available on this deployment/i)).toBeInTheDocument();
  expect(screen.getByText(/Live/)).toBeInTheDocument();   // API still shown as up
  expect(screen.queryByText(/NaN/)).not.toBeInTheDocument();
});
