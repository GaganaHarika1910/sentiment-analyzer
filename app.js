const analyzeBtn = document.getElementById("analyzeBtn");
const userInput = document.getElementById("userInput");
const resultBox = document.getElementById("result");
const loader = document.getElementById("loader");
const chartCard = document.getElementById("chartCard");

let chart = null;

analyzeBtn.addEventListener("click", async () => {
    const text = userInput.value.trim();

    if (!text) {
        resultBox.innerHTML = "⚠ Please enter some text.";
        resultBox.classList.remove("hidden");
        return;
    }

    resultBox.classList.add("hidden");
    chartCard.classList.add("hidden");
    loader.classList.remove("hidden");

    try {
        const response = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text })
        });

        const data = await response.json();

        loader.classList.add("hidden");
        resultBox.classList.remove("hidden");

        resultBox.innerHTML = `
            <strong>Sentiment:</strong> ${data.label}<br>
            <strong>Confidence:</strong> ${(data.score * 100).toFixed(2)}%
        `;

        chartCard.classList.remove("hidden");

        const labels = ["Negative", "Positive", "Neutral"];
        const probs = data.probs;

        if (chart) chart.destroy();

        const ctx = document.getElementById("probChart").getContext("2d");

        chart = new Chart(ctx, {
            type: "bar",
            data: {
                labels,
                datasets: [{
                    label: "Probability",
                    data: probs,
                    backgroundColor: [
                        "rgba(249,119,148,0.45)",
                        "rgba(252,194,235,0.45)",
                        "rgba(255,170,200,0.45)"
                    ],
                    borderColor: [
                        "#f97794",
                        "#fbc2eb",
                        "#ff9a9e"
                    ],
                    borderWidth: 2,
                    borderRadius: 16,
                }],
            },
            options: {
                scales: {
                    y: { beginAtZero: true }
                }
            }
        });

    } catch (error) {
        loader.classList.add("hidden");
        resultBox.classList.remove("hidden");
        resultBox.innerHTML = "⚠ API Error.";
    }
});
