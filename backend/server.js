
const express = require("express");
const axios = require("axios");
const cors = require("cors");
require("dotenv").config();

const app = express();

const PORT = process.env.PORT || 5000;
const PYTHON_API = process.env.PYTHON_API || "http://127.0.0.1:5001";

app.use(cors());
app.use(express.json());

// Health check
app.get("/api/health", async (req, res) => {
    try {
        const response = await axios.get(`${PYTHON_API}/api/health`);

        res.json({
            status: "success",
            message: "Node.js backend is running.",
            python: response.data
        });
    } catch (error) {
        res.status(503).json({
            status: "error",
            message: "Python ML service is unavailable."
        });
    }
});

// Get model configuration
app.get("/api/config", async (req, res) => {
    try {
        const response = await axios.get(`${PYTHON_API}/api/config`);
        res.json(response.data);
    } catch (error) {
        res.status(503).json({
            status: "error",
            message: "Unable to retrieve model configuration."
        });
    }
});

// Diabetes prediction
app.post("/api/predict", async (req, res) => {
    try {
        const response = await axios.post(
            `${PYTHON_API}/api/predict`,
            req.body
        );

        res.status(response.status).json(response.data);
    } catch (error) {
        if (error.response) {
            return res.status(error.response.status).json(error.response.data);
        }

        res.status(503).json({
            status: "error",
            message: "Unable to connect to Python ML service."
        });
    }
});

app.listen(PORT, () => {
    console.log(`Express server running at http://localhost:${PORT}`);
});
