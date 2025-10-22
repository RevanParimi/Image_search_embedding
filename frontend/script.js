// API base URL
const API_BASE_URL = window.location.origin;

// Global variables
let currentQuery = '';
let currentResults = [];

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    // Enter key to search
    document.getElementById('searchInput').addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            searchImages();
        }
    });
    
    // Click button to search
    document.getElementById('searchBtn').addEventListener('click', searchImages);
});

// Search Images
async function searchImages() {
    const query = document.getElementById('searchInput').value.trim();
    
    if (!query) {
        alert('Please enter a search query');
        return;
    }
    
    currentQuery = query;
    
    // Show loading
    showLoading();
    hideResults();
    hideNoResults();
    
    console.log('Searching for:', query); // Debug log
    
    try {
        const response = await fetch(`${API_BASE_URL}/search`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                query: query,
                top_k: 5
            })
        });
        
        console.log('Response status:', response.status); // Debug log
        
        if (!response.ok) {
            const errorText = await response.text();
            console.error('Error response:', errorText);
            throw new Error(`Search failed: ${response.status} - ${errorText}`);
        }
        
        const data = await response.json();
        console.log('Search results:', data); // Debug log
        currentResults = data.results;
        
        hideLoading();
        
        if (data.results.length > 0) {
            displayResults(data);
        } else {
            showNoResults();
        }
        
    } catch (error) {
        console.error('Search error:', error);
        hideLoading();
        alert(`Search failed: ${error.message}\n\nMake sure:\n1. API is running on port 8000\n2. Embeddings are generated\n3. Check browser console for details`);
    }
}

// Display Results
function displayResults(data) {
    const resultsSection = document.getElementById('resultsSection');
    const resultsInfo = document.getElementById('resultsInfo');
    const resultsGrid = document.getElementById('resultsGrid');
    
    // Update info
    resultsInfo.textContent = `Found ${data.total_results} matches for "${data.query}"`;
    
    // Clear previous results
    resultsGrid.innerHTML = '';
    
    // Create result cards
    data.results.forEach((result, index) => {
        const card = createResultCard(result, index);
        resultsGrid.appendChild(card);
    });
    
    // Show results
    resultsSection.classList.remove('hidden');
}

// Create Result Card
function createResultCard(result, index) {
    const card = document.createElement('div');
    card.className = 'result-card';
    
    const img = document.createElement('img');
    img.src = result.image_url;
    img.alt = `Result ${index + 1}`;
    img.onerror = () => {
        img.src = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="250" height="200"><rect fill="%23ddd" width="250" height="200"/><text x="50%" y="50%" text-anchor="middle" dy=".3em" fill="%23999">Image not found</text></svg>';
    };
    
    const info = document.createElement('div');
    info.className = 'result-info';
    
    const score = document.createElement('span');
    score.className = 'result-score';
    score.textContent = `Score: ${result.score.toFixed(3)}`;
    
    const explainBtn = document.createElement('button');
    explainBtn.className = 'explain-btn';
    explainBtn.textContent = '💡 Why this matches?';
    explainBtn.onclick = (e) => {
        e.stopPropagation();
        showExplanation(result);
    };
    
    info.appendChild(score);
    info.appendChild(explainBtn);
    
    card.appendChild(img);
    card.appendChild(info);
    
    // Click card to show explanation
    card.onclick = () => showExplanation(result);
    
    return card;
}

// Show Explanation
async function showExplanation(result) {
    const modal = document.getElementById('explanationModal');
    const modalLoading = document.getElementById('modalLoading');
    const modalBody = document.getElementById('modalBody');
    
    // Show modal with loading
    modal.classList.remove('hidden');
    modalLoading.classList.remove('hidden');
    modalBody.classList.add('hidden');
    
    try {
        const response = await fetch(`${API_BASE_URL}/explain`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                image_path: result.image_path,
                query: currentQuery,
                score: result.score
            })
        });
        
        if (!response.ok) {
            throw new Error('Explanation failed');
        }
        
        const explanation = await response.json();
        
        // Update modal content
        document.getElementById('modalImage').src = result.image_url;
        document.getElementById('modalQuery').textContent = explanation.query;
        document.getElementById('modalScore').textContent = explanation.similarity_score.toFixed(3);
        document.getElementById('modalDescription').textContent = explanation.description;
        document.getElementById('modalExplanation').textContent = explanation.explanation;
        
        // Show content
        modalLoading.classList.add('hidden');
        modalBody.classList.remove('hidden');
        
    } catch (error) {
        console.error('Error:', error);
        alert('Failed to generate explanation. Please try again.');
        closeModal();
    }
}

// Close Modal
function closeModal() {
    document.getElementById('explanationModal').classList.add('hidden');
}

// Close modal on outside click
window.onclick = (event) => {
    const modal = document.getElementById('explanationModal');
    if (event.target === modal) {
        closeModal();
    }
};

// Close modal on Escape key
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        closeModal();
    }
});

// UI Helper Functions
function showLoading() {
    document.getElementById('loadingSpinner').classList.remove('hidden');
}

function hideLoading() {
    document.getElementById('loadingSpinner').classList.add('hidden');
}

function hideResults() {
    document.getElementById('resultsSection').classList.add('hidden');
}

function showNoResults() {
    document.getElementById('noResults').classList.remove('hidden');
}

function hideNoResults() {
    document.getElementById('noResults').classList.add('hidden');
}