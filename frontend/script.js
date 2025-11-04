// Array to store comments
let comments = [];

// Load comments from localStorage on page load
function loadComments() {
  const saved = localStorage.getItem('blogComments');
  if (saved) {
    try {
      comments = JSON.parse(saved);
      comments.forEach(comment => {
        // Convert timestamp string back to Date object
        comment.timestamp = new Date(comment.timestamp);
        displayComment(comment, false); // false = don't save again
      });
      updateCommentCount();
      toggleEmptyState();
    } catch (e) {
      console.error('Error loading comments:', e);
      comments = [];
    }
  }
}

// Save comments to localStorage
function saveComments() {
  try {
    localStorage.setItem('blogComments', JSON.stringify(comments));
  } catch (e) {
    console.error('Error saving comments:', e);
  }
}

// Clear all comments
function clearAllComments() {
  if (confirm('Are you sure you want to delete all comments?')) {
    comments = [];
    localStorage.removeItem('blogComments');
    document.getElementById('commentsDisplay').innerHTML = '';
    updateCommentCount();
    toggleEmptyState();
    showNotification('All comments deleted!', 'success');
  }
}

// Delete a specific comment
function deleteComment(commentId) {
  comments = comments.filter(c => c.id !== commentId);
  const commentElement = document.querySelector(`[data-comment-id="${commentId}"]`);
  if (commentElement) {
    commentElement.remove();
  }
  saveComments();
  updateCommentCount();
  toggleEmptyState();
  showNotification('Comment deleted!', 'success');
}

// Generate random author names for demo
const authorNames = [
"Aravindh" , "Azar" , "Bharath" , "Vasanth" , "Ganesh" , "Albert" , "Saran" , "Madhan", "Benadict", "Raju" , "Agan" , "Sarath" ,  
];

// Function to get random author name
function getRandomAuthor() {
  return authorNames[Math.floor(Math.random() * authorNames.length)];
}

// Function to get author initials for avatar
function getInitials(name) {
  return name.split(' ').map(n => n[0]).join('');
}

// Function to format time (just now, minutes ago, etc.)
function getTimeAgo(date) {
  const seconds = Math.floor((new Date() - date) / 1000);
  
  if (seconds < 60) return 'Just now';
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} hours ago`;
  return `${Math.floor(seconds / 86400)} days ago`;
}

// Function to update comment count
function updateCommentCount() {
  document.getElementById('commentCount').textContent = comments.length;
}

// Function to toggle empty state
function toggleEmptyState() {
  const emptyState = document.getElementById('emptyState');
  const commentsDisplay = document.getElementById('commentsDisplay');
  
  if (comments.length === 0) {
    emptyState.classList.remove('hidden');
    commentsDisplay.classList.add('hidden');
  } else {
    emptyState.classList.add('hidden');
    commentsDisplay.classList.remove('hidden');
  }
}

// Function to create comment card HTML
function createCommentCard(comment) {
  const isToxic = comment.prediction === "toxic";
  const displayText = isToxic ? comment.rephrased : comment.originalText;
  
  const commentCard = document.createElement('div');
  commentCard.className = 'comment-card';
  commentCard.setAttribute('data-comment-id', comment.id);
  
  commentCard.innerHTML = `
    <div class="comment-header">
      <div class="comment-author">
        <div class="author-avatar">${getInitials(comment.author)}</div>
        <div class="author-info">
          <div class="author-name">${comment.author}</div>
          <div class="comment-time">${getTimeAgo(comment.timestamp)}</div>
        </div>
      </div>
      <div style="display: flex; gap: 0.5rem; align-items: center;">
        <span class="comment-badge ${isToxic ? 'rephrased' : ''}">
          ${isToxic ? ' Rephrased' : '✓ Clean'}
        </span>
        <button class="delete-btn" onclick="deleteComment(${comment.id})" title="Delete comment">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M3 6h18M19 6v14a2 2 0 01-2 2H7a2 2 0 01-2-2V6m3 0V4a2 2 0 012-2h4a2 2 0 012 2v2"/>
          </svg>
        </button>
      </div>
    </div>
    
    <div class="comment-text">${displayText}</div>
    
    ${isToxic ? `
      <div class="original-text">
        <span class="original-text-label">🔒 Original text (moderated):</span>
        <div class="original-text-content">${comment.originalText}</div>
      </div>
    ` : ''}
  `;
  
  return commentCard;
}

// Function to add comment to display
function displayComment(comment, shouldSave = true) {
  const commentsDisplay = document.getElementById('commentsDisplay');
  const commentCard = createCommentCard(comment);
  
  // Add new comment at the top
  commentsDisplay.insertBefore(commentCard, commentsDisplay.firstChild);
  
  // Update UI
  updateCommentCount();
  toggleEmptyState();
  
  // Save to localStorage
  if (shouldSave) {
    saveComments();
  }
}

// Main event listener for send button
document.getElementById("sendBtn").addEventListener("click", async () => {
  const commentInput = document.getElementById("commentInput");
  const commentText = commentInput.value.trim();
  const sendBtn = document.getElementById("sendBtn");

  // Validate input
  if (!commentText) {
    alert("Please enter a comment before sending!");
    return;
  }

  // Disable button and show loading state
  sendBtn.disabled = true;
  sendBtn.innerHTML = `
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
      <circle cx="12" cy="12" r="10"/>
    </svg>
    Processing...
  `;

  try {
    // Call the toxicity detection API
    const response = await fetch("http://127.0.0.1:8000/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: commentText })
    });

    if (!response.ok) {
      throw new Error("API request failed");
    }

    const data = await response.json();

    // Create comment object
    const comment = {
      id: Date.now(),
      author: getRandomAuthor(),
      timestamp: new Date(),
      originalText: commentText,
      prediction: data.prediction,
      rephrased: data.rephrased,
      toxicProb: data.toxic_prob,
      nonToxicProb: data.non_toxic_prob
    };

    // Add comment to array and display
    comments.unshift(comment);
    displayComment(comment);

    // Clear input
    commentInput.value = "";

    // Show success message if toxic content was moderated
    if (data.prediction === "toxic") {
      showNotification("Your comment was moderated for respectful language. ✨", "success");
    } else {
      showNotification("Comment posted successfully! ✓", "success");
    }

  } catch (err) {
    console.error("Error submitting comment:", err);
    showNotification("Error posting comment. Please try again.", "error");
  } finally {
    // Re-enable button
    sendBtn.disabled = false;
    sendBtn.innerHTML = `
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M22 2L11 13M22 2l-7 20-4-9-9-4 20-7z"/>
      </svg>
      Send Comment
    `;
  }
});

// Function to show notification
function showNotification(message, type) {
  // Create notification element
  const notification = document.createElement('div');
  notification.style.cssText = `
    position: fixed;
    top: 20px;
    right: 20px;
    padding: 1rem 1.5rem;
    background: ${type === 'success' ? '#48bb78' : '#f56565'};
    color: white;
    border-radius: 8px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    z-index: 1000;
    animation: slideInRight 0.3s ease-out;
    font-weight: 500;
  `;
  notification.textContent = message;
  
  document.body.appendChild(notification);
  
  // Remove after 3 seconds
  setTimeout(() => {
    notification.style.animation = 'slideOutRight 0.3s ease-out';
    setTimeout(() => notification.remove(), 300);
  }, 3000);
}

// Add CSS animations for notifications and delete button
const style = document.createElement('style');
style.textContent = `
  @keyframes slideInRight {
    from {
      transform: translateX(400px);
      opacity: 0;
    }
    to {
      transform: translateX(0);
      opacity: 1;
    }
  }
  
  @keyframes slideOutRight {
    from {
      transform: translateX(0);
      opacity: 1;
    }
    to {
      transform: translateX(400px);
      opacity: 0;
    }
  }
  
  .delete-btn {
    background: transparent;
    border: none;
    cursor: pointer;
    padding: 0.25rem;
    border-radius: 4px;
    color: #718096;
    transition: all 0.2s;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  
  .delete-btn:hover {
    background: #fed7d7;
    color: #e53e3e;
  }
  
  .clear-all-btn {
    background: #fc8181;
    color: white;
    border: none;
    padding: 0.5rem 1rem;
    border-radius: 8px;
    font-size: 0.9rem;
    font-weight: 600;
    cursor: pointer;
    margin-left: 1rem;
    transition: all 0.2s;
  }
  
  .clear-all-btn:hover {
    background: #f56565;
  }
`;
document.head.appendChild(style);

// Allow Enter key to submit (Shift+Enter for new line)
document.getElementById("commentInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    document.getElementById("sendBtn").click();
  }
});

// Add "Clear All" button to comments section
function addClearAllButton() {
  const commentsTitle = document.querySelector('.comments-title');
  if (commentsTitle && !document.querySelector('.clear-all-btn')) {
    const clearBtn = document.createElement('button');
    clearBtn.className = 'clear-all-btn';
    clearBtn.textContent = '🗑️ Clear All';
    clearBtn.onclick = clearAllComments;
    commentsTitle.appendChild(clearBtn);
  }
}

// Initialize: Load saved comments and setup
window.addEventListener('DOMContentLoaded', () => {
  loadComments();
  addClearAllButton();
  toggleEmptyState();
});
