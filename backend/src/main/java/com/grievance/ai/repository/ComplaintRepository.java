package com.grievance.ai.repository;

import com.grievance.ai.model.Complaint;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.stereotype.Repository;
import java.util.List;
import java.util.Map;

@Repository
public interface ComplaintRepository extends JpaRepository<Complaint, Long> {
    List<Complaint> findByUserIdOrderByCreatedAtDesc(Long userId);
    List<Complaint> findAllByOrderByCreatedAtDesc();
    List<Complaint> findByPriorityLevelOrderByCreatedAtDesc(Complaint.PriorityLevel priority);
    List<Complaint> findByStatusOrderByCreatedAtDesc(Complaint.Status status);

    @Query("SELECT c.complaintCategory as category, COUNT(c) as count FROM Complaint c GROUP BY c.complaintCategory")
    List<Map<String, Object>> countByCategory();

    @Query("SELECT c.urgencyLevel as urgency, COUNT(c) as count FROM Complaint c GROUP BY c.urgencyLevel")
    List<Map<String, Object>> countByUrgency();

    @Query("SELECT c.priorityLevel as priority, COUNT(c) as count FROM Complaint c GROUP BY c.priorityLevel")
    List<Map<String, Object>> countByPriority();
}

