const form = document.getElementById("loanForm");
const resultBox = document.getElementById("result");
const resultIcon = document.getElementById("resultIcon");
const resultLabel = document.getElementById("resultLabel");
const resultProb = document.getElementById("resultProb");
const probBar = document.getElementById("probBar");
const submitBtn = document.getElementById("submitBtn");
const btnText = document.getElementById("btnText");
const btnSpinner = document.getElementById("btnSpinner");

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const payload = {
    age: parseFloat(document.getElementById("age").value),
    income: parseFloat(document.getElementById("income").value),
    loan_amount: parseFloat(document.getElementById("loan_amount").value),
    credit_score: parseFloat(document.getElementById("credit_score").value),
    years_experience: parseFloat(document.getElementById("years_experience").value),
    education: parseInt(document.getElementById("education").value),
    employment_type: document.getElementById("employment_type").value,
    city: document.getElementById("city").value,
    gender: document.getElementById("gender").value,
  };

  submitBtn.disabled = true;
  btnText.textContent = "Analyzing...";
  btnSpinner.classList.remove("hidden");
  resultBox.classList.add("hidden");

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!res.ok) throw new Error("Server error");

    const data = await res.json();
    const pct = Math.round(data.probability * 100);

    resultBox.classList.remove("hidden", "approved", "rejected");
    resultBox.classList.add(data.approved ? "approved" : "rejected");

    resultIcon.textContent = data.approved ? "✅" : "❌";
    resultLabel.textContent = data.label;
    resultProb.textContent = `Approval probability: ${pct}%`;
    probBar.style.width = pct + "%";
  } catch {
    resultBox.classList.remove("hidden", "approved", "rejected");
    resultBox.classList.add("rejected");
    resultIcon.textContent = "⚠️";
    resultLabel.textContent = "Something went wrong";
    resultProb.textContent = "Please try again.";
    probBar.style.width = "0%";
  } finally {
    submitBtn.disabled = false;
    btnText.textContent = "Check Eligibility";
    btnSpinner.classList.add("hidden");
  }
});
