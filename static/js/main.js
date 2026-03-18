// static/js/main.js

document.addEventListener("DOMContentLoaded", function () {
  const tabs = document.querySelectorAll(".tab-button");
  const indicator = document.querySelector(".tab-indicator");
  const panels = document.querySelectorAll(".tab-panel");

  function updateIndicator(element) {
    indicator.style.width = `${element.offsetWidth}px`;
    indicator.style.left = `${element.offsetLeft}px`;
  }

  function switchTab(tab) {
    // Remove active class from all tabs and panels
    tabs.forEach((t) => t.classList.remove("active"));
    panels.forEach((p) => p.classList.remove("active"));

    // Add active class to the clicked tab and corresponding panel
    tab.classList.add("active");
    const panelId = tab.getAttribute("data-tab");
    document.getElementById(panelId).classList.add("active");

    updateIndicator(tab);
  }

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => switchTab(tab));
  });

  // Initialize the indicator on the default active tab
  const initialActiveTab = document.querySelector(".tab-button.active");
  if (initialActiveTab) {
    updateIndicator(initialActiveTab);
  }
});
