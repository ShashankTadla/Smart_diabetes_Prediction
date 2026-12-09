
import { useEffect, useState } from "react";
import "./style.css";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from "recharts";

const numericLimits = {
  BMI: { min: 10, max: 80 },
  Age: { min: 18, max: 120 },
  Stress_Score: { min: 0, max: 10 },
  Sleep_Hours: { min: 0, max: 24 },
};

function App() {
  const [config, setConfig] = useState(null);
  const [values, setValues] = useState({});
  const [simulation, setSimulation] = useState({});

  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [simulating, setSimulating] = useState(false);

  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  // Fetch configuration from Express backend
  useEffect(() => {
    const fetchConfig = async () => {
      try {
        const response = await fetch("http://localhost:5000/api/config");

        if (!response.ok) {
          throw new Error("Unable to fetch model configuration.");
        }

        const data = await response.json();
        setConfig(data);

        // Initialize patient values
        const initialValues = {};

        data.numeric.forEach((field) => {
          initialValues[field] = {
            BMI: 25,
            Age: 30,
            Stress_Score: 5,
            Sleep_Hours: 7,
          }[field] ?? "";
        });

        data.categorical.forEach((field) => {
          initialValues[field] = data.options[field][0];
        });

        setValues(initialValues);

        // Initialize simulator values
        setSimulation({
          BMI: initialValues.BMI,
          Sleep_Hours: initialValues.Sleep_Hours,
          Stress_Score: initialValues.Stress_Score,
          Diet_Type: initialValues.Diet_Type,
          Exercise_Frequency: initialValues.Exercise_Frequency,
          Smoking: initialValues.Smoking,
          Alcohol: initialValues.Alcohol,
        });

      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    };

    fetchConfig();
  }, []);

  // Handle patient form changes
  const handleChange = (field, value) => {
    setValues((prev) => ({
      ...prev,
      [field]: value,
    }));
  };

  // Handle simulator changes
  const handleSimulationChange = (field, value) => {
    setSimulation((prev) => ({
      ...prev,
      [field]: value,
    }));
  };

  // Submit original prediction
  const handleSubmit = async (event) => {
    event.preventDefault();

    setSubmitting(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch("http://localhost:5000/api/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          values,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.message || "Prediction failed.");
      }

      setResult(data);

    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  // Run what-if simulation
  const handleSimulate = async (event) => {
    event.preventDefault();

    setSimulating(true);
    setError("");

    try {
      const response = await fetch("http://localhost:5000/api/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          values,
          simulation,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.message || "Simulation failed.");
      }

      setResult(data);

    } catch (err) {
      setError(err.message);
    } finally {
      setSimulating(false);
    }
  };

  if (loading) {
    return (
      <div className="container">
        <h2>Loading diabetes prediction system...</h2>
      </div>
    );
  }

  if (!config) {
    return (
      <div className="container">
        <p className="error-message">
          {error || "Configuration unavailable."}
        </p>
      </div>
    );
  }

  return (
    <div className="container">

      {/* PAGE HEADER */}
      <header className="page-header">
        <h1>Smart Diabetes Prediction</h1>
        <p>
          Machine learning based diabetes risk estimation and
          personalized lifestyle guidance.
        </p>
      </header>

      {/* PATIENT INFORMATION FORM */}
      <section className="form-section">
        <h2>Patient Information</h2>

        <form onSubmit={handleSubmit}>
          <div className="form-grid">

            {config.numeric.map((field) => (
              <div className="form-group" key={field}>
                <label htmlFor={field}>
                  {field.replaceAll("_", " ")}
                </label>

                <input
  id={field}
  type="number"
  step="any"
  min={numericLimits[field]?.min}
  max={numericLimits[field]?.max}
  value={values[field] ?? ""}
  onChange={(e) => handleChange(field, e.target.value)}
  required
/>
              </div>
            ))}

            {config.categorical.map((field) => (
              <div className="form-group" key={field}>
                <label htmlFor={field}>
                  {field.replaceAll("_", " ")}
                </label>

                <select
                  id={field}
                  value={values[field] ?? ""}
                  onChange={(e) =>
                    handleChange(field, e.target.value)
                  }
                  required
                >
                  {config.options[field].map((option) => (
                    <option key={option} value={option}>
                      {option}
                    </option>
                  ))}
                </select>
              </div>
            ))}

          </div>

          <button type="submit" disabled={submitting}>
            {submitting ? "Analyzing..." : "Predict Diabetes Risk"}
          </button>
        </form>
      </section>

      {/* ERROR MESSAGE */}
      {error && (
        <p className="error-message">{error}</p>
      )}

      {/* PREDICTION DASHBOARD */}
      {result && (
        <div className="dashboard">

          {/* PREDICTION RESULT */}
          <section className="result-card">
  <h2>Prediction Result</h2>

  <h3>{result.result}</h3>

  <div className="probability-value">
    {Number(result.probability).toFixed(1)}%
  </div>

  <div className="probability-track">
    <div
      className="probability-fill"
      style={{
        width: `${Math.min(
          100,
          Math.max(0, Number(result.probability))
        )}%`,
      }}
    />
  </div>

  <p>
    {Number(result.probability).toFixed(1)}% model-estimated probability
  </p>
</section>

          {/* SHAP EXPLANATIONS */}
          <section className="explanation-section">
  <h2>What Influenced the Prediction?</h2>
  <p>
    These are the five strongest feature contributions returned by the model.
  </p>

  <div style={{ width: "100%", height: 320, marginTop: "20px" }}>
    <ResponsiveContainer>
      <BarChart
        data={result.explanations || []}
        layout="vertical"
        margin={{ top: 5, right: 25, left: 30, bottom: 5 }}
      >
        <CartesianGrid strokeDasharray="3 3" />
        <XAxis type="number" />
        <YAxis
          type="category"
          dataKey="name"
          width={130}
          tick={{ fontSize: 12 }}
        />
        <Tooltip />
        <Bar dataKey="value" fill="#087f8c" radius={[0, 6, 6, 0]} />
      </BarChart>
    </ResponsiveContainer>
  </div>
</section>

          {/* PERSONALIZED LIFESTYLE GUIDE */}
          <section className="lifestyle-section">
            <h2>Personalized Lifestyle Guide</h2>

            {result.lifestyle_guide?.map((guide, index) => (
              <article className="guide-card" key={index}>
                <h3>
                  {guide.rank}. {guide.title}
                </h3>

                <p>{guide.explanation}</p>

                <ul>
                  {guide.actions.map((action, actionIndex) => (
                    <li key={actionIndex}>{action}</li>
                  ))}
                </ul>
              </article>
            ))}
          </section>

          {/* ADDITIONAL HEALTH TIPS */}
          <section className="tips-section">
            <h2>Additional Health Tips</h2>

            <ul>
              {result.tips?.map((tip, index) => (
                <li key={index}>{tip}</li>
              ))}
            </ul>
          </section>

          {/* WHAT-IF SIMULATOR */}
          <section className="simulator-section">
            <h2>What-If Health Simulator</h2>

            <p>
              Modify lifestyle factors to explore how the model's
              estimated probability changes.
            </p>

            <form onSubmit={handleSimulate}>
              <div className="simulator-grid">

                {["BMI", "Sleep_Hours", "Stress_Score"].map((field) => (
                  <div className="form-group" key={field}>
                    <label htmlFor={`sim-${field}`}>
                      {field.replaceAll("_", " ")}
                    </label>

                    <input
  id={`sim-${field}`}
  type="number"
  step="any"
  min={numericLimits[field]?.min}
  max={numericLimits[field]?.max}
  value={simulation[field] ?? ""}
  onChange={(e) => handleSimulationChange(field, e.target.value)}
  required
/>
                  </div>
                ))}

                {[
                  "Diet_Type",
                  "Exercise_Frequency",
                  "Smoking",
                  "Alcohol",
                ].map((field) => (
                  <div className="form-group" key={field}>
                    <label htmlFor={`sim-${field}`}>
                      {field.replaceAll("_", " ")}
                    </label>

                    <select
                      id={`sim-${field}`}
                      value={simulation[field] ?? ""}
                      onChange={(e) =>
                        handleSimulationChange(field, e.target.value)
                      }
                      required
                    >
                      {config.options[field].map((option) => (
                        <option key={option} value={option}>
                          {option}
                        </option>
                      ))}
                    </select>
                  </div>
                ))}

              </div>

              <button type="submit" disabled={simulating}>
                {simulating
                  ? "Simulating..."
                  : "Run What-If Simulation"}
              </button>
            </form>

            {/* SIMULATION COMPARISON */}
            {result.simulated_probability !== null &&
              result.simulated_probability !== undefined && (
                <div className="simulation-result">
                  <h3>Simulation Results</h3>

                  <div className="simulation-comparison">
                    <div>
                      <span>Original Probability</span>
                      <strong>
                        {Number(result.probability).toFixed(1)}%
                      </strong>
                    </div>

                    <div>
                      <span>Simulated Probability</span>
                      <strong>
                        {Number(result.simulated_probability).toFixed(1)}%
                      </strong>
                    </div>
                  </div>

                  <p>
                    Change: {
                      (
                        Number(result.simulated_probability) -
                        Number(result.probability)
                      ).toFixed(1)
                    } percentage points
                  </p>

                  <small>
                    This is a model-based scenario comparison, not
                    a prediction of the real-world effect of changing
                    these behaviors.
                  </small>
                </div>
              )}
          </section>

          {/* PATIENT SUMMARY */}
          <section className="patient-summary">
            <h2>Submitted Patient Information</h2>

            <div className="summary-grid">
              {Object.entries(result.values || {}).map(([key, value]) => (
                <div className="summary-item" key={key}>
                  <span>{key.replaceAll("_", " ")}</span>
                  <strong>{value}</strong>
                </div>
              ))}
            </div>
          </section>

          {/* MEDICAL DISCLAIMER */}
          <p className="medical-disclaimer">
            Disclaimer: This tool provides an educational,
            model-based risk estimate. It is not a medical diagnosis.
            Consult a qualified healthcare professional for
            appropriate testing and advice.
          </p>

        </div>
      )}
    </div>
  );
}

export default App;
